# Reproduction checks

The full experimental estimates remain archived results. The checks below compare the local implementation with the original notebook and distinguish code agreement from an independent full training run.

## Reference and protocol

The original DeepLearningProject.ipynb had SHA-256 `82771a54336b0f011682b16cc962566ce6678e1da83307a0e02d5f32cc406bf9`. The published copy preserves every nonempty executable cell and the printed experiment results. Colab metadata and setup logs were omitted. Its file hash therefore differs.

Run `python -m unittest discover -s tests -v` from the repository root after setup. The tests execute selected notebook functions locally and compare them with the public implementation.

- Two CPU epochs on synthetic DSADS-shaped data matched exactly for plain, augmented and invariant models, including model weights, normalization, development F1 and clean/rotated test F1.
- All 91 archived kernel-9 checkpoints loaded and produced exactly matching logits on synthetic windows.
- Tests cover 24 rotations, ambiguous minima, solver failure, fitting mismatch, and 640 synthetic final method records including per-class recalls.
- Replaying 9,616 saved records through both implementations yielded byte-identical episode, summary, interval, sensitivity and recall CSVs. This uses the same nine input folds in both runs.

## Full score replay

The second archive supplied episodes.csv and summary.csv. Running `python scripts/replay_scores.py` on all 15,972 method records reproduced 298 summary rows, 494 paired estimates with intervals, and 108 sensitivity rows exactly at the stored precision. This includes the DSADS grid_70 gain of 0.1106 and none_90 loss of 0.1146 versus fixed matching with rejection.

The two archives together contain 91 of 117 kernel-9 weights and nine of 13 fold pickles. The missing pickles are dsads_1, dsads_6, realdisp_0 and realdisp_1. The complete episode CSV contains scores but does not include per-activity recalls. Full inference, fresh training and full regeneration of per-class recall remain unverified.


## Pilot and sensor-data checks

Run `python scripts/replay_pilots.py` to recompute the baseline, pilot, pilot bootstrap, self-placement and ablation summaries. All 754 printed decimal values matched the notebook in order at its displayed precision.

Run `python scripts/replay_activity.py raw/dsads/data/a01/p8` on the extracted DSADS archive. Three archived rotation-augmented models for fold 7 reproduced all 60 saved recall entries for activity 1 of participant 8 across 11 distinct orientations. This check uses 60 real held-out windows. The entries share windows and rotations.


Run `python scripts/replay_fold.py data/processed realdisp 3` to repeat the complete REALDISP fold that has all nine archived checkpoints. CPU inference and development tuning using the archived ideal and self-placement windows matched 1,504 method records and 47,446 per-activity recall rows within an absolute tolerance of 1e-12. The check ignores pandas column dtype metadata differences between versions. The local run used Python 3.12, PyTorch 2.15, NumPy 2.3.5, SciPy 1.18.1 and scikit-learn 1.10.
