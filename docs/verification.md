# Reproduction checks

The full experimental estimates remain archived results. The checks below compare the local implementation with the original notebook and distinguish code agreement from an independent full training run.

## Reference and protocol

The original DeepLearningProject.ipynb had SHA-256 `82771a54336b0f011682b16cc962566ce6678e1da83307a0e02d5f32cc406bf9`. The published copy preserves every nonempty executable cell and the printed experiment results. Colab metadata and setup logs were omitted. Its file hash therefore differs.

Run `python -m unittest discover -s tests -v` from the repository root after setup. The tests execute selected notebook functions locally and compare them with the public implementation.

- Two CPU epochs on synthetic DSADS-shaped data matched exactly for plain, augmented and invariant models, including model weights, normalization, development F1 and clean/rotated test F1.
- The initial 61 archived kernel-9 checkpoints loaded and produced exactly matching logits on synthetic windows.
- Tests cover 24 rotations, ambiguous minima, solver failure, fitting mismatch, and 640 synthetic final method records including per-class recalls.
- Replaying 8,976 saved records through both implementations yielded byte-identical episode, summary, interval, sensitivity and recall CSVs. This uses the same eight input folds in both runs.

## Full score replay

The second archive supplied episodes.csv and summary.csv. Running `python scripts/replay_scores.py` on all 15,972 method records reproduced 298 summary rows, 494 paired estimates with intervals, and 108 sensitivity rows exactly at the stored precision. This includes the DSADS grid_70 gain of 0.1106 and none_90 loss of 0.1146 versus fixed matching with rejection.

The two archives together contain 91 of 117 kernel-9 weights and nine of 13 fold pickles. The missing pickles are dsads_1, dsads_6, realdisp_0 and realdisp_1. The complete episode CSV contains scores but does not include per-activity recalls. Full inference, fresh training and full regeneration of per-class recall remain unverified.
