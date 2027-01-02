import tempfile
import unittest
from unittest.mock import ANY, patch

import numpy as np
import torch

from examples.data_gen import data_generation_darcy as generator
from examples.data_gen import random_sampling
from examples.data_gen import uniform_grid_solver_scalar


class TestDarcyGeneration(unittest.TestCase):
    def test_batches_preserve_operator_and_example_order(self):
        for batch_size, sizes in [(None, [3, 3]), (2, [2, 1, 2, 1])]:
            with self.subTest(batch_size=batch_size), tempfile.TemporaryDirectory() as directory:
                with patch.object(generator, "_uniform_grid_solver_scalar_batch",
                                  wraps=generator._uniform_grid_solver_scalar_batch) as solve:
                    paths = generator.generate_dataset(
                        2, 3, a_grid=13, f_grid=6, chunk_size=2,
                        batch_size=batch_size, output_dir=directory,
                    )
                self.assertEqual([call.args[1].shape[0] for call in solve.call_args_list], sizes)
                self.assertEqual(len(paths), 1)
                chunk = torch.load(paths[0], weights_only=True)
                self.assertEqual((chunk["operator_start"], chunk["operator_end"]), (0, 2))
                for key, shape in [("a", (2, 13, 13)), ("f", (2, 3, 6, 6)), ("u", (2, 3, 6, 6))]:
                    self.assertEqual(chunk[key].shape, shape)
                    self.assertEqual(chunk[key].dtype, torch.float32)

                for i, coefficient in enumerate(chunk["a"].numpy()):
                    for j, forcing in enumerate(chunk["f"][i].numpy()):
                        expected = uniform_grid_solver_scalar(coefficient, forcing, device="cpu")
                        np.testing.assert_allclose(chunk["u"][i, j].numpy(), expected,
                                                   rtol=1e-5, atol=1e-7)

    def test_invalid_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generator.generate_dataset(1, batch_size=0, output_dir=directory)

    def test_smooth_log_field_and_forcing_parameters(self):
        log_a = np.full((9, 9), 0.6)
        fields = np.full((2, 4, 4), 3.0)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(random_sampling, "sample_gaussian_field", return_value=log_a) as draw_a, \
                patch.object(generator, "sample_gaussian_gp_fft", return_value=(None, None, fields)) as draw_f:
            path, = generator.generate_dataset(
                1, 2, a_grid=9, f_grid=4, coefficient_distribution="smooth",
                a_variance=0.36, a_width=0.15, f_variance=9.0, f_length_scale=0.15,
                output_dir=directory,
            )
            draw_a.assert_called_once_with(9, 9, width=0.15, variance=0.36, seed=ANY)
            self.assertEqual(draw_f.call_args.kwargs["variance"], 9.0)
            self.assertEqual(draw_f.call_args.kwargs["length_scale"], (0.15, 0.15))
            chunk = torch.load(path, weights_only=True)
            np.testing.assert_allclose(chunk["a"][0].numpy(), np.exp(log_a))
            np.testing.assert_array_equal(chunk["f"][0].numpy(), fields)

    def test_distribution_controls_both_tensor_diagonals(self):
        for distribution in ("smooth", "discontinuous"):
            a11, a22, a12 = random_sampling.sample_tensor_diffusion(
                9, 9, distribution=distribution, variance=0, spread=1.5)
            for diagonal in (a11, a22):
                expected = 0.0 if distribution == "smooth" else 1.5
                np.testing.assert_allclose(np.abs(np.log(diagonal)), expected)
            self.assertTrue(np.all(a11 * a22 > a12**2))

    def test_invalid_sampling_settings(self):
        for key, value in [("coefficient_distribution", "other"), ("a_width", 0),
                           ("a_variance", -1), ("f_length_scale", -0.1), ("f_variance", np.nan)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                generator.generate_dataset(1, **{key: value})
