"""Small analytic tests for map recovery and evaluation conventions."""

import unittest

import numpy as np

from evaluate import fit_affine_ridge, fit_orthogonal_procrustes, linear_cka, select_affine_ridge


class AlignmentTests(unittest.TestCase):
    def test_known_orthogonal_map_with_translation(self):
        rng = np.random.default_rng(42)
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        shift = rng.normal(size=8)
        train = rng.normal(size=(240, 8)) + 5
        test = rng.normal(size=(60, 8)) - 3
        mapping = fit_orthogonal_procrustes(train, train @ rotation + shift)
        np.testing.assert_allclose(mapping.transform(test), test @ rotation + shift, atol=1e-12)
        np.testing.assert_allclose(mapping.matrix.T @ mapping.matrix, np.eye(8), atol=1e-12)

    def test_affine_recovery_and_training_center_reuse(self):
        rng = np.random.default_rng(7)
        train = rng.normal(size=(120, 4)) + 20
        transform = rng.normal(size=(4, 3))
        shift = np.array([4, -3, 7])
        mapping = fit_affine_ridge(train, train @ transform + shift, 0)
        test = rng.normal(size=(30, 4)) - 10
        np.testing.assert_allclose(mapping.transform(test), test @ transform + shift, atol=1e-11)
        np.testing.assert_allclose(mapping.source_mean, train.mean(axis=0), atol=1e-12)
        # Transforming another test collection must not fit new centering values.
        before = mapping.transform(test[:1]).copy()
        mapping.transform(np.vstack([test, np.full((4, 4), 1e6)]))
        np.testing.assert_array_equal(mapping.transform(test[:1]), before)

    def test_ridge_selected_on_validation_without_refitting(self):
        rng = np.random.default_rng(9)
        train, val = rng.normal(size=(160, 3)), rng.normal(size=(50, 3)) + 2
        coefficient = np.diag([2.0, 3.0, 4.0])
        mapping = select_affine_ridge(train, train @ coefficient, val, val @ coefficient, (1e-6, 1.0))
        self.assertEqual(mapping.ridge_lambda, 1e-6)
        np.testing.assert_allclose(mapping.source_mean, train.mean(axis=0), atol=1e-12)
        self.assertLess(mapping.validation_coordinate_mse, 1e-8)

    def test_cka_rotation_scale_and_constant_conventions(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(200, 8))
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        self.assertAlmostEqual(linear_cka(x, 7 * x @ rotation + 14), 1.0, places=12)
        self.assertIsNone(linear_cka(x, np.ones((200, 3))))
        self.assertIsNone(linear_cka(np.zeros_like(x), x))


if __name__ == "__main__":
    unittest.main()
