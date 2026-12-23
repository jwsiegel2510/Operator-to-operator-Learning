import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.darcy_dataset import DarcyDataset, load_darcy_chunks, split_operators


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
