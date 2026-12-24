import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.darcy_dataset import (DarcyDataset, DarcyOperator, fit_normalization,
                                 load_darcy_chunks, split_operators)
from utils.darcy_losses import LOSSES


def write_chunk(directory, start, end):
    # Encode operator and example IDs in every pixel so mismatches are visible.
    ids = torch.arange(start, end, dtype=torch.float32)
    values = 100 * ids[:, None] + torch.arange(6)
    f = values[:, :, None, None].expand(-1, -1, 4, 4).clone()
    torch.save({"operator_start": start, "operator_end": end,
                "a": ids[:, None, None].expand(-1, 9, 9), "f": f, "u": f + 10},
               Path(directory) / f"darcy_chunk_{start:06d}_{end:06d}.pt")


class TestDarcyDataset(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = temp.name
        write_chunk(self.directory, 0, 7)
        write_chunk(self.directory, 7, 10)
        self.operators = load_darcy_chunks(self.directory)

    def test_split_is_disjoint_exhaustive_and_reproducible(self):
        split = split_operators(self.operators, seed=42)
        self.assertEqual(split, split_operators(self.operators, seed=42))
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [8, 1, 1])
        self.assertEqual(sorted(split["train"] + split["val"] + split["test"]), list(range(10)))

    def test_global_statistics_use_all_training_pairs_and_one_coefficient_per_operator(self):
        # Different pair counts should affect forcing/solution statistics only.
        for i in (0, 1):
            a, f, u = self.operators[i]
            self.operators[i] = DarcyOperator(torch.stack([a, 3 * a, a * 0]), f[i:], u[i:])
        stats = fit_normalization(self.operators, [1, 0], inverse=True)
        for field in ("f", "u", "a"):
            values = torch.cat([getattr(self.operators[i], field).reshape(3 if field == "a" else 1, -1)
                                for i in (0, 1)], dim=1)
            expected = values.std(dim=1)
            expected[expected == 0] = 1
            torch.testing.assert_close(torch.tensor(stats[field]["mean"]), values.mean(dim=1))
            torch.testing.assert_close(torch.tensor(stats[field]["std"]), expected)

    def test_shuffled_samples_keep_pairs_and_queries_within_operator(self):
        dataset = DarcyDataset(self.operators, [2, 9], n_context=4, samples_per_operator=5)
        self.assertEqual(len(dataset), 10)
        ids = []
        for batch in DataLoader(dataset, batch_size=3, shuffle=True):
            self.assertEqual(batch["f_context"].shape[1:], (4, 1, 4, 4))
            self.assertEqual(batch["y"].shape[1:], (1, 4, 4))
            torch.testing.assert_close(batch["u_context"], batch["f_context"] + 10)
            torch.testing.assert_close(batch["y"], batch["f_query"] + 10)
            for context, query in zip(batch["f_context"], batch["f_query"]):
                examples = torch.cat((context[:, 0, 0, 0], query[:, 0, 0]))
                self.assertEqual(examples.unique().numel(), 5)
                ids.append((examples // 100).unique().item())
        self.assertEqual(sorted(ids), [2] * 5 + [9] * 5)

    def test_fixed_sampling_is_independent_of_access_order(self):
        dataset = DarcyDataset(self.operators, [9], n_context=3, fixed_seed=123)
        before = dataset[1]
        dataset[0]
        torch.testing.assert_close(before, dataset[1])

    def test_rejects_insufficient_pairs_and_overlapping_chunks(self):
        with self.assertRaises(ValueError):
            DarcyDataset(self.operators, [0], n_context=6)
        write_chunk(self.directory, 6, 8)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            load_darcy_chunks(self.directory)


class TestDarcyTraining(unittest.TestCase):
    def test_both_loss_choices_save_reloadable_checkpoints(self):
        import json

        from examples.train_fnosets_darcy import parse_args, train
        from models import FNOSets

        with tempfile.TemporaryDirectory() as directory:
            write_chunk(directory, 0, 5)
            for loss in ("l2", "h1"):
                with self.subTest(loss=loss):
                    output = Path(directory) / loss
                    args = parse_args([
                        "--data-dir", directory, "--output-dir", str(output), "--loss", loss,
                        "--epochs", "1", "--n-context", "2", "--samples-per-operator", "2",
                        "--n-modes", "2", "2", "--hidden-channels", "4",
                        "--encoder-layers", "1", "--decoder-layers", "1", "--device", "cpu",
                    ])
                    if loss == "l2":
                        args.epochs = 3
                        args.scheduler = "cosine"
                        args.min_lr = 1e-5
                    metrics = train(args)
                    self.assertEqual(args.weight_decay, 1e-4)
                    self.assertEqual(args.channel_mlp_expansion, 2.0)
                    self.assertTrue(args.normalize)
                    for row in metrics["history"]:
                        self.assertEqual(row["train"], row["train_" + loss])
                        self.assertEqual(row["val"], row["val_" + loss])
                    self.assertEqual(metrics["best_val"], min(r["val"] for r in metrics["history"]))
                    self.assertEqual(metrics["test"], metrics["test_" + loss])
                    rates = [item["lr"] for item in metrics["history"]]
                    expected = [1e-3, 0.000505, 1e-5] if loss == "l2" else [1e-3]
                    torch.testing.assert_close(rates, expected)
                    self.assertEqual(metrics, json.loads((output / "metrics.json").read_text()))
                    split = json.loads((output / "run.json").read_text())["operator_ids"]
                    self.assertEqual(split, split_operators(range(5)))
                    best = torch.load(output / "best.pt", weights_only=True)
                    self.assertEqual(best["loss"], loss)
                    self.assertEqual(best["val_loss"], metrics["best_val"])
                    model = FNOSets(**best["model_config"])
                    model.load_state_dict(best["model_state_dict"])
                    for branch in (model.f_context_encoder, model.u_context_encoder,
                                   model.f_query_encoder, model.decoder):
                        self.assertEqual(branch.fno_blocks.channel_mlp[0].fcs[0].out_channels, 8)
                    operators = load_darcy_chunks(directory)
                    self.assertEqual(best["model_config"]["normalization"],
                                     fit_normalization(operators, split["train"]))
                    model.eval()
                    for name, prefix in (("val", "best_val"), ("test", "test")):
                        data = DarcyDataset(operators, split[name], 2, 2, fixed_seed=args.seed)
                        batch = next(iter(DataLoader(data, batch_size=2)))
                        target = batch.pop("y")
                        with torch.no_grad():
                            prediction = model(**batch)
                        for key, metric in LOSSES.items():
                            self.assertAlmostEqual(metrics[prefix + "_" + key],
                                                   metric(prediction, target).item(), places=5)
