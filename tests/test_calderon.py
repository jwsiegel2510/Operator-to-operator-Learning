"""End-to-end checks for the two observation formats and three Calderón models."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from examples.data_gen.data_generation_calderon import generate_dataset
from examples.train_fnosets_calderon import parse_args, train
from models import FNOSetsCalderon
from utils.calderon_dataset import (CalderonDataset, CalderonOperator, dirichlet_factor,
                                    fit_calderon_normalization, load_calderon_chunks)
from utils.darcy_run import save_checkpoint


class TestCalderonModels(unittest.TestCase):
    def test_shapes_gradients_invariance_and_batch_independence(self):
        torch.manual_seed(9)
        d, n = torch.randn(2, 2, 3, 1, 6)
        for approach in FNOSetsCalderon.approaches:
            with self.subTest(approach=approach):
                model = FNOSetsCalderon(approach, (4, 4), 4, 1, 1, output_activation="softplus")
                a = model(d, n)
                self.assertEqual(a.shape, (2, 1, 8, 8))
                self.assertTrue((a > 0).all())
                torch.testing.assert_close(a, model(d.flip(1), n.flip(1)))
                torch.testing.assert_close(a[:1], model(d[:1], n[:1]))
                torch.testing.assert_close(a, model(d.repeat(1, 2, 1, 1), n.repeat(1, 2, 1, 1)))
                a.square().mean().backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                with self.assertRaises(ValueError):
                    model(d, n[:, :1])

    def test_matrix_uses_only_paired_empirical_moments(self):
        d = torch.tensor([[[1., 2., -1.], [0., 1., 3.]]])
        n = torch.tensor([[[2., -1., 1.], [0., 4., 2.]]])
        model = FNOSetsCalderon("matrix", (2, 2), 4, 1, 1)
        features = model.encode_context(d[:, :, None], n[:, :, None])
        for channel, values in enumerate((n, d)):
            expected = sum(torch.outer(x, y) for x, y in zip(values[0], d[0])) / 2
            torch.testing.assert_close(features[0, channel, 1:-1, 1:-1], expected)
        self.assertEqual(features[:, :, 0].abs().sum(), 0)

    def test_lift_uses_bottom_edge_and_zero_corners(self):
        model = FNOSetsCalderon("lift", (2, 2), 4, 1, 1)
        d, n = torch.randn(2, 2, 3, 1, 4)
        lifted = []
        for encoder in (model.d_encoder, model.n_encoder):
            encoder.register_forward_pre_hook(lambda module, inputs: lifted.append(inputs[0]))
        model(d, n)
        for value, source in zip(lifted, (d, n)):
            expected = torch.nn.functional.pad(source.flatten(0, 1), (1, 1))
            torch.testing.assert_close(value, expected[..., None] * torch.linspace(1, 0, 6))


class TestCalderonData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def generate(self, storage, **kwargs):
        path = self.root / storage
        generate_dataset(5, 4, boundary_grid=6, storage=storage, batch_size=3, device="cpu",
                         output_dir=path, seed=7, **kwargs)
        return load_calderon_chunks(path)

    def test_probe_factors_and_errors(self):
        x = torch.arange(1, 7) / 7
        factor = dirichlet_factor(6, "gaussian", d_variance=3, d_length_scale=0.2)
        covariance = 3 * torch.exp(-0.5 * ((x[:, None] - x) / 0.2).square())
        torch.testing.assert_close(factor @ factor.T, covariance)
        sine = dirichlet_factor(6, "sine", sine_modes=3, spectral_decay=1.5)
        k = torch.arange(1, 4)
        torch.testing.assert_close(sine, torch.sin(torch.pi * x[:, None] * k) * k.pow(-1.5))
        with self.assertRaises(ValueError):
            dirichlet_factor(6, sine_modes=7)
        with self.assertRaises(ValueError):
            dirichlet_factor(6, spectral_decay=-1)
        with self.assertRaises(ValueError):
            generate_dataset(1, a_variance=-1, output_dir=self.root)

    def test_same_conductivity_and_flux_across_formats(self):
        matrix, meta = self.generate("matrix", chunk_size=3)
        pairs, _ = self.generate("pairs", chunk_size=2, d_distribution="gaussian")
        self.assertEqual(meta["boundary_grid"], 6)
        for i, op in pairs.items():
            self.assertTrue((op.a > 0).all())
            torch.testing.assert_close(op.a, matrix[i].a, rtol=0, atol=0)
            self.assertEqual(op.d.shape, (4, 6))
            self.assertIsNone(op.dtn)
            self.assertIsNone(matrix[i].d)
            # Batched CG terminates at slightly different iterations for each RHS.
            discrepancy = (op.n - op.d @ matrix[i].dtn.T).norm() / op.n.norm()
            self.assertLess(discrepancy, 5e-4)
        with self.assertRaises(FileExistsError):
            self.generate("pairs")
        with self.assertRaisesRegex(ValueError, "stored pairs"):
            CalderonDataset(pairs, [0], n_context=5)
        with self.assertRaisesRegex(ValueError, "Cannot change"):
            train(self.args("pairs", "1d", "--d-distribution", "sine"))

    def test_context_draws_and_dynamic_normalization(self):
        matrix, _ = self.generate("matrix")
        factor = dirichlet_factor(6, sine_modes=3)
        data = CalderonDataset(matrix, [3], n_context=9, factor=factor, fixed_seed=77)
        sample = data[0]
        self.assertEqual(set(sample), {"d_context", "n_context", "y"})
        self.assertEqual(sample["d_context"].shape, (9, 1, 6))
        torch.testing.assert_close(sample["y"][0], matrix[3].a)
        torch.testing.assert_close(sample["n_context"][:, 0], sample["d_context"][:, 0] @ matrix[3].dtn.T)
        torch.testing.assert_close(sample, data[0])
        random_data = CalderonDataset(matrix, [3], n_context=9, factor=factor)
        self.assertFalse(torch.equal(random_data[0]["d_context"], random_data[0]["d_context"]))
        matrix[4] = CalderonOperator(torch.zeros(8, 8), dtn=torch.full((6, 6), float("nan")))
        stats = fit_calderon_normalization(matrix, [3], factor=factor)
        self.assertAlmostEqual(stats["a"]["mean"][0], matrix[3].a.double().mean().item())
        expected = (matrix[3].dtn.double() @ factor.double()).square().sum() / 6
        self.assertAlmostEqual(stats["n"]["std"][0], expected.sqrt().item())
        self.assertAlmostEqual(stats["d"]["std"][0], (factor.double().square().sum() / 6).sqrt().item())

    def args(self, storage, approach, *extra):
        return parse_args([
            "--data-dir", str(self.root / storage), "--output-dir", str(self.root / f"{storage}-{approach}"),
            "--approach", approach, "--device", "cpu", "--no-progress", "--epochs", "1",
            "--samples-per-operator", "2", "--batch-size", "2", "--n-context", "3",
            "--n-modes", "2", "2", "--hidden-channels", "4", "--encoder-layers", "1",
            "--decoder-layers", "1", *extra,
        ])

    def test_all_approaches_train_reload_and_share_splits(self):
        for storage in ("pairs", "matrix"):
            ops, _ = self.generate(storage)
            extra = ["--d-distribution", "gaussian", "--loss", "h1"] if storage == "matrix" else []
            splits = None
            for approach in FNOSetsCalderon.approaches:
                with self.subTest(storage=storage, approach=approach):
                    args = self.args(storage, approach, *extra)
                    metrics = train(args)
                    self.assertTrue(math.isfinite(metrics["test_h1"]))
                    self.assertEqual(len(metrics["test_l2_by_depth"]), 8)
                    output = Path(args.output_dir)
                    run = json.loads((output / "run.json").read_text())
                    splits = splits or run["operator_ids"]
                    self.assertEqual(run["operator_ids"], splits)
                    best = torch.load(output / "best.pt", weights_only=True)
                    model = FNOSetsCalderon(**best["model_config"])
                    model.load_state_dict(best["model_state_dict"])
                    self.assertEqual(model.approach, approach)
                    factor = dirichlet_factor(6, **run["data_metadata"]["training_probes"])
                    test = CalderonDataset(ops, splits["test"], 3, 2, factor=factor, fixed_seed=args.seed)
                    batch = next(iter(torch.utils.data.DataLoader(test, batch_size=2)))
                    target = batch.pop("y")
                    pred = model.eval()(**batch)
                    relative = (pred - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)
                    self.assertAlmostEqual(relative.mean().item(), metrics["test_l2"], places=5)
                    depth = (pred - target).flatten(0, 2).norm(dim=0) / target.flatten(0, 2).norm(dim=0)
                    torch.testing.assert_close(torch.tensor(metrics["test_l2_by_depth"]), depth)
            self.assertEqual(len(list((self.root / storage / ".fnosets-cache").glob("*.json"))), 1)

    def test_dynamic_context_resume_and_cache_invalidation(self):
        self.generate("matrix")
        args = self.args("matrix", "1d", "--checkpoint-every", "1", "--spectral-decay", "0.5")
        expected = train(args)
        args.output_dir += "-resume"

        def interrupt(path, state):
            save_checkpoint(path, state)
            if path.name == "last.pt" and state["partial_epoch"]:
                raise KeyboardInterrupt

        with patch("utils.darcy_training.save_checkpoint", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                train(args)
        args.resume = True
        actual = train(args)
        self.assertEqual(actual["test_l2"], expected["test_l2"])
        self.assertEqual(actual["history"][0]["train_l2"], expected["history"][0]["train_l2"])
        args.spectral_decay = 0.75
        with self.assertRaises(ValueError):
            train(args)
        train(self.args("matrix", "matrix", "--spectral-decay", "0.75"))
        self.assertEqual(len(list((self.root / "matrix" / ".fnosets-cache").glob("*.json"))), 2)
