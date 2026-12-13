from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd


DISPLAY_METHODS = ["plain", "fixed+reject", "mixture+reject", "rotaug", "invariant"]


def load_fold_outputs(results_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(results_dir.glob("*.pkl")):
        with path.open("rb") as handle:
            episodes, _ = pickle.load(handle)
        frames.append(episodes)
    if not frames:
        raise FileNotFoundError(f"No fold pickles found in {results_dir}")
    return pd.concat(frames, ignore_index=True)


def participant_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    participant = (
        episodes.groupby(["ds", "case", "name", "subject"], as_index=False)["f1"]
        .mean()
    )
    summary = (
        participant.groupby(["ds", "case", "name"], as_index=False)["f1"]
        .mean()
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/final_eval"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    csv_file = args.results_dir / "episodes.csv"
    expected = {"dsads": 8, "realdisp": 5}
    found = {
        dataset: len(list(args.results_dir.glob(f"{dataset}_*.pkl")))
        for dataset in expected
    }
    for dataset, count in found.items():
        if not csv_file.exists() and count != expected[dataset]:
            print(
                f"WARNING: {dataset} has {count}/{expected[dataset]} supplied fold files; "
                "the table below summarizes only the available folds."
            )
    episodes = pd.read_csv(csv_file, float_precision="round_trip") if csv_file.exists() else load_fold_outputs(args.results_dir)
    summary = participant_summary(episodes)
    table = summary[summary["name"].isin(DISPLAY_METHODS)].pivot(
        index=["ds", "case"], columns="name", values="f1"
    )
    table = table.reindex(columns=[name for name in DISPLAY_METHODS if name in table])
    print(table.round(4).to_string())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.reset_index().to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
