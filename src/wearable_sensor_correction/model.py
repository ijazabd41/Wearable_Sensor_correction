"""Kernel-9 model and feature order from DeepLearningProject.ipynb."""

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from .rotations import proper_axis_rotations, apply_rotation
from functools import lru_cache


@lru_cache(None)
def rotations(device):
    return torch.tensor(proper_axis_rotations(), dtype=torch.float32, device=device)


def rotate(x, idx):  # x: (N,T,6), idx: (N,)
    M = rotations(x.device)[idx]
    return torch.cat(
        [x[..., :3] @ M.transpose(1, 2), x[..., 3:] @ M.transpose(1, 2)], -1
    )


def invariant(x, lags):
    a, g = x[..., :3], x[..., 3:]
    m = max(lags)
    f = [a.norm(dim=-1)[:, m:], g.norm(dim=-1)[:, m:]]
    for l in lags:
        for v in (a, g):
            f.append((v[:, m:] * v[:, m - l : -l]).sum(-1))
    return torch.stack(f, -1)


def block(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 9, padding=4), nn.BatchNorm1d(o), nn.ReLU())


class CNN(nn.Module):
    def __init__(self, ch, n):
        super().__init__()
        self.f = nn.Sequential(
            block(ch, 32),
            nn.MaxPool1d(2),
            block(32, 64),
            nn.MaxPool1d(2),
            block(64, 128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.h = nn.Linear(128, n)

    def forward(self, x):
        return self.h(self.f(x.transpose(1, 2)).squeeze(-1))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b) for b in x.split(512)]).argmax(1).cpu().numpy()


def mf1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


class ActivityCNN(CNN):
    def __init__(self, input_channels, classes, kernel_size=9):
        if kernel_size != 9:
            raise ValueError("Notebook checkpoints use kernel size 9")
        super().__init__(input_channels, classes)


def invariant_features(windows, lags):
    return invariant(torch.as_tensor(windows, dtype=torch.float32), lags).numpy()


def random_rotation_augmentation(
    windows: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    rotations = proper_axis_rotations()
    output = np.empty_like(windows)
    for index, window in enumerate(windows):
        output[index] = apply_rotation(window, rotations[rng.integers(len(rotations))])
    return output
