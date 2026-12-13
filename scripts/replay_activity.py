"""Replay archived fold 7 recall using UCI DSADS a01/p8, segments 31–60."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import evaluate as ev


def replay(directory):
    windows = []
    for i in range(31, 61):
        data = np.loadtxt(directory / f"s{i:02d}.txt", delimiter=",", dtype=np.float32)
        assert data.shape == (125, 45)
        windows.extend([data[:50, 18:24], data[50:100, 18:24]])
    x = torch.tensor(np.stack(windows), device=ev.dev_)
    ev.CK = Path("checkpoints")
    models = ev.load_models("dsads", 7, "rotaug")
    # DSADS supplies exactly 120 windows per class for each participant.
    # Recreate the sampling schedule from metadata alone. This baseline
    # ignores calibration signals, but draws consume RNG between rotations.
    labels = np.repeat(np.arange(19), 120)
    episodes = ev.episode_list(
        "dsads",
        labels,
        np.full(len(labels), 8),
        np.tile(np.arange(120), 19),
        8,
        {"pi": np.full(19, 1 / 19)},
        "ideal",
        np.random.default_rng([7, 8, 0]),
    )
    _, saved = pd.read_pickle("results/final_eval/dsads_7.pkl")
    target = saved[
        (saved.name == "rotaug") & (saved.activity == 1) & (saved.subject == 8)
    ]
    assert len(episodes) == len(target) == 60
    scores = {}
    for episode, row in zip(episodes, target.itertuples()):
        case, _, _, _, _, _, _, Q = episode
        assert case == row.case
        key = Q.tobytes()
        if key not in scores:
            pred = ev.logits_pred(models, "rotaug", ev.turn(x, Q), (1, 3, 5))
            scores[key] = np.mean([(p == 0).mean() for p in pred])
        np.testing.assert_allclose(scores[key], row.recall, rtol=0, atol=1e-12)
    print(
        f"Matched {len(target)} activity-recall rows across {len(scores)} distinct rotations."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    replay(parser.parse_args().directory)
