from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.optimize import nnls

from .rotations import proper_axis_rotations
from .summaries import moment_summary, transform_summary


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
    proportions, _ = nnls(matrix, vector, maxiter=5000)
    if proportions.sum() == 0:
        raise ValueError("Zero mixture mass")
    else:
        proportions /= proportions.sum()
    residual = vector[:-1] - matrix[:-1] @ proportions
    return proportions, float((residual**2).sum())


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
    rotations = proper_axis_rotations()
    try:
        _, results = _costs(moment_summary(fit_windows), references, scales)
        costs = np.array([item[0] for item in results])
        best, improvement, gap = rank_candidates(costs)
        summary = moment_summary(verify_windows)
        _, v0 = fit_mixture(summary, references, scales)
        _, v1 = fit_mixture(
            transform_summary(summary, rotations[best]), references, scales
        )
        accepted = bool(
            best
            and improvement >= thresholds.minimum_relative_improvement
            and gap >= thresholds.minimum_separation
            and (v0 - v1) / (v0 + 1e-12) >= thresholds.minimum_verification_improvement
            and costs[best] <= thresholds.maximum_mismatch
        )
        selected = best if accepted else 0
        return CorrectionDecision(
            rotations[selected], selected, accepted, costs[best], v1, results[best][1]
        )
    except Exception:
        # The final notebook keeps the original axes on any failed fit.
        return CorrectionDecision(
            rotations[0], 0, False, np.inf, np.inf, np.full(references.shape[1], np.nan)
        )


def rank_candidates(costs):
    """Ambiguous minima fall back to identity, even if identity is not tied."""
    near = np.flatnonzero(costs <= costs.min() * (1 + 1e-6) + 1e-10)
    best = int(near[0]) if len(near) == 1 else 0
    first, second = np.sort(costs)[:2]
    denom = costs[0] + 1e-12
    return best, (costs[0] - costs[best]) / denom, (second - first) / denom
