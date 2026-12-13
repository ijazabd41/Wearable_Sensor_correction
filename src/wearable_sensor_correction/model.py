from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # Core geometry can be checked before the ML extras are installed.
    torch = None
    nn = None

from .rotations import apply_rotation, proper_axis_rotations


def invariant_features(windows: np.ndarray, lags: tuple[int, int, int]) -> np.ndarray:
    """Build two magnitudes and six lagged dot products per time step."""
    values = np.asarray(windows, dtype=np.float32)
    if values.ndim != 3 or values.shape[-1] != 6:
        raise ValueError("windows must have shape (n, time, 6)")
    acceleration, gyroscope = values[..., :3], values[..., 3:]
    features = [
        np.linalg.norm(acceleration, axis=-1),
        np.linalg.norm(gyroscope, axis=-1),
    ]
    for vectors in (acceleration, gyroscope):
        for lag in lags:
            dots = np.zeros(values.shape[:2], dtype=np.float32)
            dots[:, lag:] = np.sum(vectors[:, lag:] * vectors[:, :-lag], axis=-1)
            features.append(dots)
    return np.stack(features, axis=-1)


if nn is not None:
    class ActivityCNN(nn.Module):
        """Kernel-9 1D CNN described in the report."""

        def __init__(self, input_channels: int, classes: int, kernel_size: int = 9):
            super().__init__()
            padding = kernel_size // 2
            self.features = nn.Sequential(
                nn.Conv1d(input_channels, 32, kernel_size, padding=padding),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size, padding=padding),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size, padding=padding),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Linear(128, classes)

        def forward(self, values):
            encoded = self.features(values.transpose(1, 2)).squeeze(-1)
            return self.classifier(encoded)
else:
    class ActivityCNN:  # pragma: no cover - exercised only before dependency setup.
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to construct ActivityCNN")


def random_rotation_augmentation(windows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rotations = proper_axis_rotations()
    output = np.empty_like(windows)
    for index, window in enumerate(windows):
        output[index] = apply_rotation(window, rotations[rng.integers(len(rotations))])
    return output
