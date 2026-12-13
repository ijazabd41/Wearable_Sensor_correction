import unittest

import numpy as np

from wearable_sensor_correction.correction import search_correction
from wearable_sensor_correction.model import invariant_features
from wearable_sensor_correction.rotations import apply_rotation, proper_axis_rotations
from wearable_sensor_correction.summaries import class_references, moment_summary


class CoreTests(unittest.TestCase):
    def test_rotation_group_has_24_unique_proper_matrices(self):
        rotations = proper_axis_rotations()
        self.assertEqual(rotations.shape, (24, 3, 3))
        self.assertTrue(np.array_equal(rotations[0], np.eye(3)))
        self.assertEqual(len({tuple(rotation.ravel()) for rotation in rotations}), 24)
        self.assertTrue(np.allclose(np.linalg.det(rotations), 1.0))

    def test_invariant_features_survive_shared_axis_rotation(self):
        rng = np.random.default_rng(4)
        windows = rng.normal(size=(5, 50, 6)).astype(np.float32)
        rotation = proper_axis_rotations()[9]
        before = invariant_features(windows, (1, 3, 5))
        after = invariant_features(apply_rotation(windows, rotation), (1, 3, 5))
        self.assertTrue(np.allclose(before, after, atol=1e-5))

    def test_identity_is_kept_when_calibration_matches_references(self):
        rng = np.random.default_rng(8)
        windows = np.concatenate(
            [rng.normal(-2, 0.2, (12, 40, 6)), rng.normal(2, 0.2, (12, 40, 6))]
        )
        labels = np.repeat([0, 1], 12)
        subjects = np.tile(np.repeat([1, 2], 6), 2)
        _, references = class_references(windows, labels, subjects)
        decision = search_correction(windows[:8], windows[8:12], references, np.ones(27))
        self.assertEqual(decision.candidate_index, 0)
        self.assertFalse(decision.accepted)
        self.assertEqual(moment_summary(windows[:8]).shape, (27,))


if __name__ == "__main__":
    unittest.main()
