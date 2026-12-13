"""Core components for activity-mixture-aware wearable sensor correction."""

from .correction import CorrectionDecision, CorrectionThresholds, search_correction
from .model import ActivityCNN, invariant_features
from .rotations import apply_rotation, proper_axis_rotations
from .summaries import class_references, moment_summary

__all__ = [
    "ActivityCNN",
    "CorrectionDecision",
    "CorrectionThresholds",
    "apply_rotation",
    "class_references",
    "invariant_features",
    "moment_summary",
    "proper_axis_rotations",
    "search_correction",
]
