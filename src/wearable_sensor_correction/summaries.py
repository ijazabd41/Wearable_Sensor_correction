from __future__ import annotations

import numpy as np

from .rotations import block_rotation


UPPER_TRIANGLE = np.triu_indices(6)


def moment_summary(windows: np.ndarray) -> np.ndarray:
    """Return six means plus 21 raw second moments for a collection of windows."""
    values = np.asarray(windows, dtype=float)
    if values.shape[-1] != 6:
        raise ValueError("Expected six sensor channels")
    values = values.reshape(-1, values.shape[-2], 6)
    mean = values.mean(1).mean(0)
    second = (np.einsum("nti,ntj->nij", values, values) / values.shape[1]).mean(0)
    return np.concatenate((mean, second[UPPER_TRIANGLE]))


def unpack_summary(summary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    summary = np.asarray(summary, dtype=float)
    if summary.shape != (27,):
        raise ValueError("A moment summary must contain 27 values")
    second = np.zeros((6, 6), dtype=float)
    second[UPPER_TRIANGLE] = summary[6:]
    second[(UPPER_TRIANGLE[1], UPPER_TRIANGLE[0])] = summary[6:]
    return summary[:6], second


def transform_summary(summary: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    mean, second = unpack_summary(summary)
    lifted = block_rotation(rotation)
    transformed_second = lifted @ second @ lifted.T
    return np.concatenate((lifted @ mean, transformed_second[UPPER_TRIANGLE]))


def class_references(
    windows: np.ndarray, labels: np.ndarray, subjects: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average within participant first, then across participants for each class."""
    labels = np.asarray(labels)
    subjects = np.asarray(subjects)
    classes = np.unique(labels)
    references = []
    for label in classes:
        participant_summaries = [
            moment_summary(windows[(labels == label) & (subjects == subject)])
            for subject in np.unique(subjects[labels == label])
        ]
        references.append(np.mean(participant_summaries, axis=0))
    return classes, np.stack(references, axis=1)
