import unittest

import numpy as np

from examples.data_gen import darcy_solver_2d as solver
from examples.data_gen import random_sampling as sampling


class TestDarcyCaches(unittest.TestCase):
    def test_repeated_operator_reuses_multipliers_without_modifying_inputs(self):
        caches = (solver._derivative_factors, solver._laplace_scaling)
        for cache in caches:
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

        rng = np.random.default_rng(12)
        u = rng.normal(size=(3, 6, 9))
        a = solver.extend_coefficients(np.ones((8, 11)), 6, 9)
        u.flags.writeable = a.flags.writeable = False
        # For unit diffusion, the preconditioned operator is the identity.
        for batch in (u, u[:1]):
            result = solver.apply_preconditioned_operator(a, None, a, batch)
            np.testing.assert_allclose(result, batch, atol=1e-12, rtol=1e-12)

        self.assertEqual(solver._derivative_factors.cache_info().misses, 2)
        self.assertEqual(solver._laplace_scaling.cache_info().misses, 1)
        for cache in caches:
            self.assertGreater(cache.cache_info().hits, 0)

    def test_spectrum_reuse_preserves_seeds_and_sample_independence(self):
        cache = sampling._covariance_sqrt_spectrum
        cache.cache_clear()
        self.addCleanup(cache.cache_clear)

        def draw(seed, count=1, variance=1.0):
            return sampling.sample_gaussian_gp_fft(
                7, 9, length_scale=[0.5, 0.8], variance=variance,
                n_samples=count, seed=seed)[2]

        batch = draw(41, 2)
        np.testing.assert_array_equal(batch[0], draw(41)[0])
        self.assertFalse(np.array_equal(batch[0], batch[1]))
        self.assertFalse(np.array_equal(batch[0], draw(42)[0]))
        self.assertEqual(cache.cache_info().misses, 1)
        self.assertEqual(cache.cache_info().hits, 2)
        np.testing.assert_array_equal(draw(41, variance=0.0), 0.0)
        self.assertEqual(cache.cache_info().misses, 2)
