from __future__ import annotations

from itertools import permutations, product

import numpy as np


def proper_axis_rotations() -> np.ndarray:
    """Return the 24 signed axis permutations with determinant +1.

    The identity is always candidate zero, matching the report's convention.
    """
    matrices: list[np.ndarray] = []
    for order in permutations(range(3)):
        permutation = np.eye(3)[list(order)]
        for signs in product((1.0, -1.0), repeat=3):
            candidate = np.diag(signs) @ permutation
            if np.isclose(np.linalg.det(candidate), 1.0):
                matrices.append(candidate)
    identity = np.eye(3)
    matrices.sort(key=lambda value: 0 if np.array_equal(value, identity) else 1)
    return np.stack(matrices)


def apply_rotation(windows: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply one shared 3D rotation to accelerometer and gyroscope channels."""
    values = np.asarray(windows)
    if values.shape[-1] != 6:
        raise ValueError("Expected the final axis to contain six channels")
    rotation = np.asarray(rotation, dtype=values.dtype)
    if rotation.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    acceleration = values[..., :3] @ rotation.T
    gyroscope = values[..., 3:] @ rotation.T
    return np.concatenate((acceleration, gyroscope), axis=-1)


def block_rotation(rotation: np.ndarray) -> np.ndarray:
    """Lift a 3D rotation to the six sensor channels."""
    result = np.zeros((6, 6), dtype=float)
    result[:3, :3] = rotation
    result[3:, 3:] = rotation
    return result
