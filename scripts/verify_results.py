"""Compare a fresh full evaluation against the three archived CSVs."""

import argparse
from pathlib import Path
import pandas as pd

KEYS = {
    "ci": ["ds", "case", "compare"],
    "sensitivity": ["ds", "name", "state", "mix"],
    "per_class_recall": ["ds", "name", "case", "activity"],
}


def verify(actual, expected):
    if actual.resolve() == expected.resolve():
        raise ValueError("Provide independently regenerated results")
    for name, keys in KEYS.items():

        def read(root):
            return (
                pd.read_csv(root / (name + ".csv"))
                .set_index(keys, verify_integrity=True)
                .sort_index()
            )

        left, right = read(actual), read(expected)
        pd.testing.assert_frame_equal(
            left, right, check_exact=False, rtol=0, atol=1e-12
        )
        print(name, len(left), "rows matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--expected", type=Path, default=Path("results/final_eval"))
    a = parser.parse_args()
    verify(a.actual, a.expected)
