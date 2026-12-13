from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy.optimize import nnls as _scipy_nnls
except ImportError:  # Lightweight fallback for structural checks before setup.
    _scipy_nnls = None

from .rotations import proper_axis_rotations
from .summaries import moment_summary, transform_summary


def _nnls(matrix: np.ndarray, vector: np.ndarray) -> tuple[np.ndarray, float]:
    if _scipy_nnls is not None:
        return _scipy_nnls(matrix, vector)
    solution = np.maximum(np.linalg.lstsq(matrix, vector, rcond=None)[0], 0.0)
    residual = matrix @ solution - vector
    return solution, float(np.linalg.norm(residual))


@dataclass(frozen=True)
class CorrectionThresholds:
    minimum_relative_improvement: float = 0.0
    minimum_separation: float = 0.0
    minimum_verification_improvement: float = 0.0
    maximum_mismatch: float = float("inf")


@dataclass(frozen=True)
class CorrectionDecision:
    rotation: np.ndarray
    candidate_index: int
    accepted: bool
    fit_cost: float
    verification_cost: float
    proportions: np.ndarray


def fit_mixture(
    target: np.ndarray,
    references: np.ndarray,
    scales: np.ndarray | None = None,
    sum_penalty: float = 100.0,
) -> tuple[np.ndarray, float]:
    """Approximate a simplex fit using nonnegative least squares and a sum penalty."""
    target = np.asarray(target, dtype=float)
    references = np.asarray(references, dtype=float)
    scale = np.ones_like(target) if scales is None else np.asarray(scales, dtype=float)
    scale = np.maximum(scale, 1e-12)
    matrix = references / scale[:, None]
    vector = target / scale
    matrix = np.vstack((matrix, np.full((1, references.shape[1]), sum_penalty)))
    vector = np.append(vector, sum_penalty)
    proportions, _ = _nnls(matrix, vector)
    if proportions.sum() == 0:
        proportions[:] = 1.0 / len(proportions)
    else:
        proportions /= proportions.sum()
    residual = (target - references @ proportions) / scale
    return proportions, float(residual @ residual)


def _costs(summary: np.ndarray, references: np.ndarray, scales: np.ndarray):
    rotations = proper_axis_rotations()
    results = []
    for rotation in rotations:
        proportions, cost = fit_mixture(
            transform_summary(summary, rotation), references, scales
        )
        results.append((cost, proportions))
    return rotations, results


def search_correction(
    fit_windows: np.ndarray,
    verify_windows: np.ndarray,
    references: np.ndarray,
    scales: np.ndarray,
    thresholds: CorrectionThresholds = CorrectionThresholds(),
) -> CorrectionDecision:
    rotations, fit_results = _costs(moment_summary(fit_windows), references, scales)
    ordered = np.argsort([item[0] for item in fit_results])
    best_index, second_index = int(ordered[0]), int(ordered[1])
    best_cost, proportions = fit_results[best_index]
    identity_cost = fit_results[0][0]

    verify_summary = moment_summary(verify_windows)
    _, verify_candidate = fit_mixture(
        transform_summary(verify_summary, rotations[best_index]), references, scales
    )
    _, verify_identity = fit_mixture(verify_summary, references, scales)

    relative_fit = (identity_cost - best_cost) / max(identity_cost, 1e-12)
    separation = (fit_results[second_index][0] - best_cost) / max(
        fit_results[second_index][0], 1e-12
    )
    relative_verify = (verify_identity - verify_candidate) / max(verify_identity, 1e-12)
    accepted = bool(
        best_index != 0
        and relative_fit >= thresholds.minimum_relative_improvement
        and separation >= thresholds.minimum_separation
        and relative_verify >= thresholds.minimum_verification_improvement
        and verify_candidate <= thresholds.maximum_mismatch
    )
    selected = best_index if accepted else 0
    return CorrectionDecision(
        rotation=rotations[selected],
        candidate_index=selected,
        accepted=accepted,
        fit_cost=best_cost,
        verification_cost=verify_candidate,
        proportions=proportions,
    )
