"""Run the trusted notebook's reporting steps on the archived pilot CSVs."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

cells = json.loads(
    Path("notebooks/DeepLearningProject.ipynb").read_text(encoding="utf8")
)["cells"]
root = Path("results")
for i, variable, filename, marker in [
    (3, "res", "step3_results_k9", "per_sub ="),
    (4, "final", "step4_results", "cols = ['f1'"),
    (5, "f", "step4_results", "f['harm'] ="),
    (6, "r", "step6_self", "ps = r.groupby"),
    (7, "a", "step7_ablations", "a['group'] ="),
]:
    code = "".join(cells[i]["source"])
    code = code[code.rindex(marker) :]
    code = "\n".join(line for line in code.splitlines() if ".to_csv(" not in line)
    frame = pd.read_csv(
        root / (filename + ".csv"), float_precision="round_trip" if i != 5 else None
    )
    out = StringIO()
    with (
        redirect_stdout(out),
        pd.option_context("display.width", 250, "display.max_columns", 30),
    ):
        exec(code, dict(pd=pd, np=np, **{variable: frame}))

    def values(text):
        return [float(v) for v in re.findall(r"-?\d+\.\d+", text)]

    numbers = values(out.getvalue())
    saved = values(cells[i]["outputs"][0]["text"])
    assert numbers and numbers == saved, f"Mismatch in notebook cell {i}"
    print(filename, len(numbers), "printed values matched")
