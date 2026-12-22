import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.data_gen import data_generation_darcy as generator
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
