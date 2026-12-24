import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from examples.data_gen import uniform_grid_solver_tensor
from examples.data_gen.data_generation_darcy import generate_dataset
from examples.train_fnosets_inverse_darcy import parse_args, train
from models import FNOSetsInverse
from utils.darcy_dataset import DarcyDataset, load_darcy_chunks
from utils.darcy_losses import coefficient_h1, coefficient_l2


class TestFNOSetsInverse(unittest.TestCase):
    @torch.no_grad()
    def test_activation_is_applied_in_physical_units(self):
        f, u = torch.randn(2, 2, 3, 1, 6, 8)
        stats = {"f": {"mean": [0.0], "std": [1.0]}, "u": {"mean": [0.0], "std": [1.0]},
                 "a": {"mean": [1.0, 2.0, -0.2], "std": [2.0, 3.0, 0.5]}}
        model = FNOSetsInverse(n_modes=(4, 4), hidden_channels=4, encoder_layers=1,
                               decoder_layers=1, coefficient_type="tensor",
                               normalization=stats, output_activation="identity")
        # Fix the standardized decoder output to -1 in every channel.
        model.decoder.register_forward_hook(lambda module, inputs, output: -torch.ones_like(output))
        raw = model(f, u)
        torch.testing.assert_close(raw[0, :, 0, 0], torch.tensor([-1.0, -1.0, -0.7]))
        model.output_activation = "softplus"
        constrained = model(f, u)
        torch.testing.assert_close(constrained[:, :2],
                                   torch.nn.functional.softplus(raw[:, :2]) + 1e-6)
        self.assertTrue((constrained[:, 0] * constrained[:, 1] > constrained[:, 2].square()).all())
        self.assertTrue((constrained[:, 2] < 0).all())

    def test_prediction_grid_permutation_invariance_and_positivity(self):
        f, u = torch.randn(2, 2, 3, 1, 6, 8)
        for kind, channels in [("scalar", 1), ("tensor", 3)]:
            model = FNOSetsInverse(n_modes=(4, 4), hidden_channels=4, encoder_layers=1,
                                   decoder_layers=1, coefficient_type=kind, output_shape=(13, 17))
            a = model(f, u)
            self.assertEqual(a.shape, (2, channels, 13, 17))
            torch.testing.assert_close(a, model(f.flip(1), u.flip(1)))
            self.assertTrue((a[:, :2] > 0).all())
            if kind == "tensor":
                self.assertTrue((a[:, 0] * a[:, 1] > a[:, 2].square()).all())
            coefficient_h1(a, torch.ones_like(a)).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_coefficient_losses_use_full_matrix_and_physical_spacing(self):
        target = torch.ones(1, 3, 5, 7)
        target[:, 2] = 0
        prediction = target.clone()
        prediction[:, 2] = 0.5
        # Two off-diagonal errors of 0.5 and two unit diagonal targets.
        for loss in (coefficient_l2, coefficient_h1):
            torch.testing.assert_close(loss(prediction, target), torch.tensor(0.5))
        ramp = torch.linspace(0, 1, 5).view(1, 1, 5, 1)
        target = target[:, :1]
        expected = (ramp.square().mean() + 1).sqrt()
        torch.testing.assert_close(coefficient_h1(target + ramp, target), expected)

    def test_matrix_layout_and_coefficient_type_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "darcy_chunk_000000_000001.pt"
            a = torch.tensor([[2., -0.5], [-0.5, 3.]]).expand(1, 7, 7, 2, 2).clone()
            chunk = dict(a=a, f=torch.ones(1, 2, 4, 4), u=torch.zeros(1, 2, 4, 4),
                         operator_start=0, operator_end=1)
            torch.save(chunk, path)
            operators = load_darcy_chunks(directory, "tensor")
            sample = DarcyDataset(operators, [0], n_context=2, inverse=True)[0]
            self.assertEqual(set(sample), {"f_context", "u_context", "y"})
            torch.testing.assert_close(sample["y"][:, 0, 0], torch.tensor([2., 3., -0.5]))
            with self.assertRaisesRegex(ValueError, "Expected scalar"):
                load_darcy_chunks(directory, "scalar")
            a[0, 0, 0, 0, 1] = 0
            torch.save(chunk, path)
            with self.assertRaisesRegex(ValueError, "symmetric"):
                load_darcy_chunks(directory, "tensor")

    def test_tensor_batch_matches_independent_solves(self):
        with tempfile.TemporaryDirectory() as directory:
            generate_dataset(1, 3, a_grid=13, f_grid=6, coefficient_type="tensor",
                             batch_size=2, output_dir=directory)
            a, f, u = load_darcy_chunks(directory, "tensor")[0]
            a11, a22, a12 = a.numpy()
            self.assertTrue(np.all(a11 * a22 > a12**2))
            for forcing, solution in zip(f, u):
                expected = uniform_grid_solver_tensor(a11, a12, a22, forcing.numpy(), device="cpu")
                np.testing.assert_allclose(solution.numpy(), expected, rtol=1e-5, atol=1e-7)

    def test_inverse_training_and_checkpoint_for_both_types(self):
        with tempfile.TemporaryDirectory() as directory:
            for kind, loss in [("scalar", "l2"), ("tensor", "h1")]:
                data = Path(directory) / kind
                output = Path(directory) / f"run-{kind}"
                generate_dataset(3, 2, a_grid=9, f_grid=4, coefficient_type=kind, output_dir=data)
                args = parse_args([
                    "--data-dir", str(data), "--output-dir", str(output), "--loss", loss,
                    "--coefficient-type", kind, "--epochs", "1", "--n-context", "2",
                    "--samples-per-operator", "2", "--hidden-channels", "4", "--n-modes", "2", "2",
                    "--encoder-layers", "1", "--decoder-layers", "1", "--device", "cpu",
                ])
                self.assertEqual(args.output_activation, "identity")
                if kind == "tensor":
                    args.output_activation = "softplus"
                metrics = train(args)
                for name in ("test_l2", "test_h1", "best_val_l2", "best_val_h1"):
                    self.assertTrue(math.isfinite(metrics[name]))
                best = torch.load(output / "best.pt", weights_only=True)
                model = FNOSetsInverse(**best["model_config"])
                model.load_state_dict(best["model_state_dict"])
                self.assertEqual(model.output_shape, (9, 9))
                self.assertEqual(model.coefficient_type, kind)
                self.assertEqual(model.output_activation, args.output_activation)
                self.assertEqual(model.a_mean.shape, (model.coefficient_channels, 1, 1))
