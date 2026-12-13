import re, json
from pathlib import Path
import numpy as np, pandas as pd

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("raw", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
SRC, OUT = args.output, args.raw
SRC.mkdir(parents=True, exist_ok=False)


def save(name, X, meta):
    X = np.stack(X).astype(np.float32)
    meta = np.array(meta, dtype=np.int32)
    assert np.isfinite(X).all()
    np.savez_compressed(
        SRC / f"{name}.npz",
        X=X,
        y=meta[:, 0],
        subject=meta[:, 1],
        order=meta[:, 2],
        block=meta[:, 3],
    )
    print(
        name,
        X.shape,
        "classes:",
        len(np.unique(meta[:, 0])),
        "subjects:",
        len(np.unique(meta[:, 1])),
    )


# REALDISP: 100-sample windows
data = {"ideal": ([], []), "self": ([], [])}
for p in sorted((OUT / "realdisp").rglob("*.log")):
    m = re.match(r"subject(\d+)_(ideal|self)\.log", p.name)
    if not m:
        continue
    s, sc = int(m[1]), m[2]
    if sc == "self" and s in (6, 13):
        continue
    df = pd.read_csv(p, sep=r"\s+", header=None)
    x = df.iloc[:, 67:73].to_numpy(np.float32)
    y = df[119].to_numpy(int)
    edges = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
    X, meta = data[sc]
    order = 0
    for block, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if y[a] == 0:
            continue
        for i in range(a, b - 99, 100):
            X.append(x[i : i + 100])
            meta.append((y[a] - 1, s, order, block))
            order += 1
for sc, (X, meta) in data.items():
    save(f"realdisp_{sc}", X, meta)

# DSADS: 50-sample windows, two per segment
X, meta = [], []
root = next((OUT / "dsads").rglob("a01/p1/s01.txt")).parents[2]
for a in range(1, 20):
    for s in range(1, 9):
        for seg in range(1, 61):
            p = root / f"a{a:02d}/p{s}/s{seg:02d}.txt"
            d = np.loadtxt(p, delimiter=",", dtype=np.float32)[:, 18:24]
            for k, i in enumerate((0, 50)):
                X.append(d[i : i + 50])
                meta.append((a - 1, s, (seg - 1) * 2 + k, seg))
save("dsads", X, meta)


# Participant folds
def folds(subjects, k):
    parts = np.array_split(np.random.default_rng(0).permutation(subjects), k)
    out = []
    for i in range(k):
        test, dev = parts[i], parts[(i + 1) % k]
        train = np.setdiff1d(subjects, np.r_[test, dev])
        out.append(
            dict(
                train=train.tolist(),
                dev=sorted(dev.tolist()),
                test=sorted(test.tolist()),
            )
        )
    return out


F = {"realdisp": folds(np.arange(1, 18), 5), "dsads": folds(np.arange(1, 9), 8)}
(SRC / "folds.json").write_text(json.dumps(F, indent=1))
print(json.dumps(F["realdisp"]))
