"""Regression checks above the CPU parallelization thresholds."""
import unittest

import numpy as np

from sim import gravity, physics


@unittest.skipUnless(hasattr(physics._fastphysics, 'merger_cloud_batch'), 'rebuild fastphysics')
class LargeFieldTests(unittest.TestCase):
    def test_tree_receivers_with_exact_opening(self):
        n = 2051
        rng = np.random.default_rng(11)
        x, y = rng.normal(size=(2, n)) * 500
        x[:20] = y[:20] = 0  # multiple bodies in the deepest leaf
        mass = rng.uniform(1, 30, n)
        fx, fy = np.empty(n), np.empty(n)
        ok = physics._fastphysics.bh_forces(
            x, y, mass, fx, fy, n, gravity.MOLECULAR_CLOUD_GRAVITY_CONSTANT,
            gravity.BARNES_HUT_SOFTENING ** 2, 0., gravity.BARNES_HUT_MAX_DEPTH)
        self.assertTrue(ok)
        np.testing.assert_allclose((fx, fy), gravity.forces_brute(x, y, mass),
                                   rtol=1e-11, atol=1e-10)

    def test_overlapping_wave_batches_match_sequential_kicks(self):
        fast = physics._fastphysics
        rng = np.random.default_rng(37)
        x, y, vx, vy, shock = rng.normal(size=(5, 3000))
        expected = vx.copy(), vy.copy(), shock.copy()
        # Include zero energy, partial exhaustion and an uneven last batch.
        waves = np.array([(i/50, 0., 1., 6., (0., .01, 50.)[i % 3]) for i in range(19)])
        left = [fast.pulse_cloud_kicks(x, y, *expected, a, b, r, .5, strength,
                                     1.5, 1/60, 3., energy)
                for a, b, r, strength, energy in waves]
        actual = fast.merger_cloud_batch(x, y, vx, vy, shock, waves, .5, 1/60, 3.)
        np.testing.assert_array_equal(actual, left)
        np.testing.assert_array_equal((vx, vy, shock), expected)
