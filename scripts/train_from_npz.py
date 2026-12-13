import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from wearable_sensor_correction.model import CNN, invariant, rotate, predict, mf1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folds", type=Path, default=Path("folds.json"))
    parser.add_argument("--dataset", choices=("dsads", "realdisp"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--variant", choices=("plain", "rotaug", "invariant"), default="plain"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def train(ds, fold, seed, kind, data, F, output, epochs=200, patience=30):
    dev_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = np.load(data)
    X = torch.tensor(d["X" if "X" in d else "x"], dtype=torch.float32, device=dev_)
    y = d["y"]
    sub = d["subject"]
    lags = (1, 5, 10) if ds == "realdisp" else (1, 3, 5)
    sp = F[ds][fold]
    tr, dv, te = [np.flatnonzero(np.isin(sub, sp[k])) for k in ("train", "dev", "test")]
    prep = (lambda x: invariant(x, lags)) if kind == "invariant" else (lambda x: x)
    base = prep(X[tr])
    mean, std = base.mean((0, 1)), base.std((0, 1)) + 1e-6
    norm = lambda x: (prep(x) - mean) / std

    Xdv = X[dv]
    if kind == "rotaug":
        g = np.random.default_rng(123)
        Xdv = rotate(Xdv, torch.tensor(g.integers(0, 24, len(dv)), device=dev_))
    Xdv = norm(Xdv)

    n = int(y.max()) + 1
    model = CNN(base.shape[-1], n).to(dev_)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Y = torch.tensor(y, dtype=torch.long, device=dev_)
    best, wait, state = -1, 0, None
    for epoch in range(epochs):
        model.train()
        for b in torch.tensor(np.random.permutation(tr), device=dev_).split(128):
            if len(b) < 2:
                continue
            x = X[b]
            if kind == "rotaug":
                x = rotate(x, torch.randint(0, 24, (len(b),), device=dev_))
            loss = nn.functional.cross_entropy(model(norm(x)), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = mf1(y[dv], predict(model, Xdv))
        if score > best:
            best, wait, state = score, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if wait >= patience:
            break
    model.load_state_dict(state)

    rows = []
    for s in sp["test"]:
        if ds == "realdisp" and s == 7:
            continue
        i = np.flatnonzero(sub == s)
        clean = mf1(y[i], predict(model, norm(X[i])))
        rot = np.mean(
            [
                mf1(
                    y[i],
                    predict(
                        model, norm(rotate(X[i], torch.full((len(i),), r, device=dev_)))
                    ),
                )
                for r in range(1, 24)
            ]
        )
        rows.append(
            dict(
                ds=ds,
                fold=fold,
                seed=seed,
                kind=kind,
                subject=s,
                clean=clean,
                rotated=rot,
                dev=best,
            )
        )
    torch.save(
        dict(state=state, mean=mean.cpu(), std=std.cpu(), n=n, rows=rows), output
    )
    return rows


if __name__ == "__main__":
    a = parse_args()
    print(
        train(
            a.dataset,
            a.fold,
            a.seed,
            a.variant,
            a.data,
            json.loads(a.folds.read_text()),
            a.output,
            a.epochs,
            a.patience,
        )
    )
