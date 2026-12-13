# Wearable Sensor Correction When Activity Patterns Change

This repository accompanies the NUST Deep Learning semester project by Abdullah Ijaz, Rida Zainab, and Sikandar Hayat Khan. It studies a practical ambiguity in wearable activity recognition: a change in the activities present during calibration can resemble a change in sensor orientation.

The implemented approach keeps a trained 1D CNN frozen, searches 24 physically valid signed axis rotations, and fits an activity mixture for every candidate. A verification-and-rejection stage can keep the original orientation when the evidence for correction is weak.

## Main finding

Mixture fitting is useful in some rotated DSADS conditions, but it is not a universal safeguard. In the final paired evaluation, mixture correction with rejection reached 0.4953 macro-F1 on `DSADS/grid_70`, compared with 0.3846 for fixed matching with rejection. In the unrotated `DSADS/none_90` condition, however, it fell to 0.4686, below fixed matching (0.5831) and no correction (0.6345). Robust training remained the strongest option in most displaced conditions.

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
python -m unittest discover -s tests -v
python scripts/summarize_results.py --results-dir results/final_eval
```

The summary command reads the saved fold-level pickles and prints participant-aggregated macro-F1 values. It warns when the supplied archive contains only a subset of folds; the report's committed CSVs remain the source for the complete paired comparisons. The command does not retrain models.

## Train from processed windows

Raw UCI archives are intentionally not redistributed. Prepare an `.npz` file containing:

- `x`: float array shaped `(windows, time, 6)`;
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

## Reproducibility note

The supplied submission archive contained checkpoints, fold definitions, final evaluation pickles, and CSV summaries, but not the original `DeepLearningProject.ipynb` referenced in the draft report. The code in this repository is a clean modular reconstruction of the documented method and provides verification and training entry points. The committed saved outputs remain the evidence for the exact reported numbers.

## License and attribution

Project code is provided for academic review. Dataset ownership and licensing remain with the original UCI dataset authors and repositories.
