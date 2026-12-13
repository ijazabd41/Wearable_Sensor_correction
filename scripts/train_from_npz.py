from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wearable_sensor_correction.model import (
    ActivityCNN,
    invariant_features,
    random_rotation_augmentation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folds", type=Path, default=Path("folds.json"))
    parser.add_argument("--dataset", choices=("dsads", "realdisp"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--variant", choices=("plain", "rotaug", "invariant"), default="plain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def transform(values: np.ndarray, variant: str, dataset: str) -> np.ndarray:
    if variant != "invariant":
        return values.astype(np.float32)
    lags = (1, 3, 5) if dataset == "dsads" else (1, 5, 10)
    return invariant_features(values, lags)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    arrays = np.load(args.data)
    x, y, subject = arrays["x"], arrays["y"].astype(int), arrays["subject"].astype(int)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))[args.dataset]
    split = folds[args.fold]
    masks = {name: np.isin(subject, participants) for name, participants in split.items()}

    raw_train = x[masks["train"]]
    if args.variant == "rotaug":
        raw_train = random_rotation_augmentation(raw_train, np.random.default_rng(args.seed))
    mean = raw_train.mean(axis=(0, 1), keepdims=True)
    std = raw_train.std(axis=(0, 1), keepdims=True).clip(min=1e-6)
    x_train = (raw_train - mean) / std
    x_dev_raw = x[masks["dev"]]
    x_dev = (x_dev_raw - mean) / std
    x_train = transform(x_train, args.variant, args.dataset)
    x_dev = transform(x_dev, args.variant, args.dataset)
    y_train, y_dev = y[masks["train"]], y[masks["dev"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = int(y.max()) + 1
    model = ActivityCNN(x_train.shape[-1], classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=128,
        shuffle=True,
    )

    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predictions = model(torch.from_numpy(x_dev).to(device)).argmax(1).cpu().numpy()
        score = f1_score(y_dev, predictions, average="macro", zero_division=0)
        print(f"epoch={epoch + 1:03d} dev_macro_f1={score:.4f}")
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "variant": args.variant,
            "dataset": args.dataset,
            "fold": args.fold,
            "seed": args.seed,
            "mean": mean,
            "std": std,
            "dev_macro_f1": best_score,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
