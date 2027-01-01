# Checkpoints

## Stage 1 — Find the moment

Initial persistent two-view index, collection search, temporal clause heuristic, contact sheet and reproducibility notes. Preserve this commit when adding later stages.

## Stage 1 revision — Representation reliability

Preserved initial commit 460ce021315c5a5a467e709dae64b0e24bedab90. Added departure-clause variants, independent view fallback, literal ranking mode, paired visual judgments, transfer probes, evaluation scripts and regression tests. All five published answers and both companion artifacts are unchanged.

## Stage 1 revision — Paired exclusions

Extended departure parsing to paired exclusions. Q05c now returns the pedestrian at 48.5 s. The earlier 14/15 result remains in history and the crop still misses Q05c. Seven tests passed.

## Stage 2 — Small objects and interactions

Replayed locked Stage 1 on four clips before editing. Added eight local views, interaction reranking, a paired contact sheet, two regression tests and a 13-query evidence review. The Stage 1 snapshot remains at 74ff45bb7d9c05d847cb58922e1c09a34d22c08e.

## Stage 2 robustness audit

Added a four-way ranking comparison, new wording, external clips, view agreement and storage tests. Replayed all 47 rankings twice. The submitted Stage 1 code and published Stage 2 predictions remain in history.

## Stage 2 wording revision

Added scene cues, alternative action wording and a standing-versus-seated transition test. Rechecked 26 development variants, 13 reserved variants and eight external prompts. See WORDING.md.

## Stage 2 external probe follow-up

Added small-count contrast and room context. Retained the initial 6/8 transfer result separately from the tuned 8/8 replay.

## Stage 3 — Evidence rejection

Saved all 20 frozen answers before editing. Added object and color checks, interaction reranking, decision diagnostics, new tests and separate calibration notes.

## Stage 3 follow-up

Corrected two development misses with short-query normalization and subject contrast. Preserved all 20 assessment answers and reported three false acceptances on eight reserved negatives.

## Stage 4 — Repeated search

Preserved the 24-query Stage 3 replay, added clip-local ordering and bounded text-vector reuse, and measured synchronized cold and warm runs. See STAGE4.md.
