"""Recompute full final statistics from the archived method-level records."""

from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from evaluate import aggregate_scores

root = Path("results/final_eval")
res = pd.read_csv(root / "episodes.csv", float_precision="round_trip")
assert (
    len(res) == 15972
    and not res.duplicated(["ds", "subject", "case", "rep", "name"]).any()
)
with TemporaryDirectory() as tmp:
    aggregate_scores(res, Path(tmp))
    for name in ("summary", "ci", "sensitivity"):
        actual = pd.read_csv(Path(tmp) / (name + ".csv"))
        expected = pd.read_csv(root / (name + ".csv"))
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, check_exact=True
        )
        print(name, len(actual), "rows matched exactly")
