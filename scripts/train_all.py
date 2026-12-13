"""Fresh 117-model notebook run. Never mix regenerated and archived weights."""

import argparse
import json
from pathlib import Path
import pandas as pd
from train_from_npz import train

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    folds = json.loads((a.data / "folds.json").read_text())
    if folds != json.loads(Path("folds.json").read_text()):
        raise ValueError("Processed folds differ from the submitted split")
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for ds, splits in folds.items():
        data = a.data / ("dsads.npz" if ds == "dsads" else "realdisp_ideal.npz")
        for fold in range(len(splits)):
            for seed in range(3):
                for kind in ("plain", "rotaug", "invariant"):
                    out = a.output / f"{ds}_f{fold}_s{seed}_{kind}.pt"
                    print(out, flush=True)
                    rows.extend(train(ds, fold, seed, kind, data, folds, out))
    df = pd.DataFrame(rows)
    df.to_csv(a.output / "step3_results_k9.csv", index=False)
    print(
        df.groupby(["ds", "kind", "subject"])[["clean", "rotated"]]
        .mean()
        .groupby(["ds", "kind"])
        .mean()
        .round(3)
    )
