"""Rerun development tuning and inference for a complete archived fold."""

import argparse, json, tempfile
from pathlib import Path
import pandas as pd
import evaluate as ev

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("dataset", choices=["dsads", "realdisp"])
    p.add_argument("fold", type=int)
    a = p.parse_args()
    name = f"{a.dataset}_{a.fold}.pkl"
    with tempfile.TemporaryDirectory() as tmp:
        ev.evaluate(
            a.data,
            json.loads(Path("folds.json").read_text()),
            Path(tmp),
            Path("checkpoints"),
            selected=(a.dataset, a.fold),
        )
        actual = pd.read_pickle(Path(tmp) / name)
        saved = pd.read_pickle(Path("results/final_eval") / name)
        for left, right in zip(actual, saved):
            pd.testing.assert_frame_equal(
                left,
                right,
                check_dtype=False,
                check_column_type=False,
                rtol=0,
                atol=1e-12,
            )
            print(len(left), "rows matched")
