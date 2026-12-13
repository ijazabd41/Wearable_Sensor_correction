# Wearable Sensor Correction When Activity Patterns Change

This repository accompanies the NUST Deep Learning semester project by Abdullah Ijaz, Rida Zainab, and Sikandar Hayat Khan. It studies a practical ambiguity in wearable activity recognition: a change in the activities present during calibration can resemble a change in sensor orientation.

The implemented approach keeps a trained 1D CNN frozen, searches 24 physically valid signed axis rotations, and fits an activity mixture for every candidate. A verification-and-rejection stage can keep the original orientation when the evidence for correction is weak.

## Main finding

With rejection enabled for both methods, mixture fitting gained 0.1106 macro-F1 over fixed matching on DSADS/grid_70 (95% participant-bootstrap interval 0.0129 to 0.2125). On DSADS/none_90 it lost 0.1146 (interval −0.2073 to −0.0218). These paired estimates come from [ci.csv](results/final_eval/ci.csv). Run `python scripts/replay_scores.py` to reproduce all summary, interval and sensitivity rows from the complete episode file. Section 9 of the report describes the notebook parity checks and their limits.

## Repository contents

- `src/wearable_sensor_correction/`: modular implementation of the reported CNN, invariant features, rotation search, moment summaries, and mixture fitting.
- `scripts/summarize_results.py`: rebuilds concise final-result tables from the supplied fold pickles and CSV files.
- `scripts/train_from_npz.py`: trains plain, rotation-augmented, or invariant CNNs from processed participant-window arrays.
- `tests/test_core.py`: deterministic checks for the rotation group, invariant features, and identity correction.
- `results/final_eval/`: supplied paired-evaluation fold files and summary CSVs.
- `checkpoints/`: supplied kernel-9 model checkpoints.
- `folds.json`: participant-level train/development/test splits.
- `docs/`: final submission report.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Verify the implementation

```bash
python scripts/replay_scores.py
python -m unittest discover -s tests -v
python scripts/summarize_results.py --results-dir results/final_eval
```

The summary command reads the saved fold-level pickles and prints participant-aggregated macro-F1 values. It warns when the supplied archive contains only a subset of folds; the report's committed CSVs remain the source for the complete paired comparisons. The command does not retrain models.

## Train from processed windows

Raw UCI archives are intentionally not redistributed. Prepare an `.npz` file containing:

- `X` (or `x` for single-model training): float array shaped `(windows, time, 6)`;
- `y`: zero-based integer activity labels;
- `subject`: integer participant identifier for each window.

Then run, for example:

```bash
python scripts/train_from_npz.py \
  --data processed_dsads.npz \
  --folds folds.json \
  --dataset dsads \
  --fold 0 \
  --variant rotaug \
  --seed 0 \
  --output checkpoints/reproduction_dsads_f0_s0_rotaug.pt
```

The training script uses only training participants to calculate normalization statistics, monitors development macro-F1 for early stopping, and never uses the test split for model selection.

## Dataset sources

- [REALDISP Activity Recognition Dataset](https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset)
- [Daily and Sports Activities Dataset](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities)

The report uses the REALDISP left lower-arm sensor and the DSADS left-arm sensor. Windows last two seconds at each dataset's native sampling rate.

## Reproduce the paired evaluation

The [Colab notebook](notebooks/DeepLearningProject.ipynb) preserves the original executable cells and printed experiment results. It expects a GPU and uses a Google Drive folder named DL_Project. Use a fresh folder for a new run because the notebook skips cached folds and models. For a local run, extract each UCI archive under `raw/realdisp` or `raw/dsads`, then run from the repository root.

```bash
python scripts/prepare.py raw data/processed
python scripts/train_all.py data/processed data/weights
python scripts/evaluate.py --data data/processed --checkpoints data/weights --output data/evaluation
python scripts/verify_results.py data/evaluation
```

The trainer uses five REALDISP and eight DSADS folds, three seeds, and three variants. A GPU is recommended. The scripts also support CPU. Device, library versions and floating-point differences can change selected epochs and thresholds. The evaluator tunes on development participants, scores each held-out participant, and resamples participants 2,000 times. The comparison checks every key and numeric field of ci.csv, sensitivity.csv and per_class_recall.csv with absolute tolerance 1e-12. Output directories must be new.

With all 13 original fold pickles, regenerate the CSVs without inference:

```bash
python scripts/evaluate.py --aggregate-only path/to/all/folds --output data/replay
python scripts/verify_results.py data/replay
```

Only load trusted checkpoints and pickles. The tests also execute selected cells of the included notebook. The archive contains 91 of 117 kernel-9 checkpoints and nine of 13 final fold files. The full evaluation refuses incomplete inputs. See [verification details](docs/verification.md) for the checks run and the remaining gaps.

## License and attribution

Project code is provided for academic review. Dataset ownership and licensing remain with the original UCI dataset authors and repositories.
