import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from examples import train_fnosets_darcy as forward
from examples import train_fnosets_inverse_darcy as inverse
from utils.darcy_dataset import DarcyDataset, load_darcy_chunks
from utils.darcy_run import Progress, dataset_id, normalization_cache_path, save_checkpoint
from utils.darcy_training import _TrainingSampler


class TestDarcyMonitoring(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.chunk = self.root / "darcy_chunk_000000_000007.pt"
        self.generate(0)
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))

    def generate(self, seed):
        g = torch.Generator().manual_seed(seed)
        torch.save(dict(a=torch.rand(7, 5, 5, generator=g) + 1,
                        f=torch.randn(7, 5, 4, 4, generator=g),
                        u=torch.randn(7, 5, 4, 4, generator=g),
                        operator_start=0, operator_end=7), self.chunk)

    def args(self, script, name, *extra):
        return script.parse_args([
            "--data-dir", str(self.root), "--output-dir", str(self.root / name),
            "--epochs", "3", "--n-context", "2", "--samples-per-operator", "2",
            "--batch-size", "3", "--n-modes", "2", "2", "--hidden-channels", "4",
            "--encoder-layers", "1", "--decoder-layers", "1", "--device", "cpu",
            "--loss", "h1", "--scheduler", "cosine", *extra,
        ])

    def test_progress_and_shared_cache(self):
        args = self.args(forward, "first", "--epochs", "1", "--scheduler", "constant")
        result = forward.train(args)
        for text in ("Normalizing f", "Normalizing u", "Train", "Validation", "L2=", "H1=",
                     "ETA", "duration=", "4/4 (100%)"):
            self.assertIn(text, self.log.getvalue())
        row = result["history"][0]
        self.assertGreater(row["epoch_seconds"], row["val_seconds"])
        self.assertGreater(row["val_seconds"], 0)
        self.log.truncate(0)
        self.log.seek(0)
        inverse.train(self.args(inverse, "second", "--epochs", "1", "--scheduler", "constant"))
        self.assertIn("Using cached training statistics for f, u", self.log.getvalue())
        self.assertNotIn("Normalizing f", self.log.getvalue())
        self.assertIn("Normalizing a", self.log.getvalue())
        with patch("utils.darcy_dataset.torch.var_mean", side_effect=AssertionError("cache miss")):
            forward.train(self.args(forward, "third", "--epochs", "1", "--scheduler", "constant"))
        cache = self.root / ".fnosets-cache"
        self.assertEqual(len(list(cache.glob("*.json"))), 1)
        forward.train(self.args(forward, "other", "--seed", "1", "--epochs", "1", "--scheduler", "constant"))
        self.assertEqual(len(list(cache.glob("*.json"))), 2)
        old = dataset_id(self.root)
        self.generate(23)
        self.assertNotEqual(old, dataset_id(self.root))
        with self.assertRaisesRegex(ValueError, "different Darcy chunks"):
            args.resume = True
            forward.train(args)

    def test_resume_matches_uninterrupted_across_short_last_batch(self):
        for script, partial in ((forward, True), (inverse, False)):
            name = "forward" if partial else "inverse"
            with self.subTest(name=name):
                expected = script.train(self.args(script, name + "_full"))
                args = self.args(script, name, "--checkpoint-every", "2", "--no-progress")
                output = Path(args.output_dir)

                def interrupt(path, state):
                    save_checkpoint(path, state)
                    if (path.name == "last.pt" and state["epoch"] == 1
                            and bool(state["partial_epoch"]) == partial):
                        raise KeyboardInterrupt

                with patch("utils.darcy_training.save_checkpoint", interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        script.train(args)
                saved = torch.load(output / "last.pt", weights_only=True)
                self.assertEqual(saved["epoch"], 1)
                if partial:
                    self.assertEqual(saved["partial_epoch"]["samples"], 6)
                with self.assertRaises(FileExistsError):
                    script.train(args)
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    script.train(self.args(script, name, "--resume", "--batch-size", "4"))
                args.resume = True
                with patch("utils.darcy_training.fit_normalization", side_effect=AssertionError):
                    actual = script.train(args)
                for a, b in zip(expected["history"], actual["history"], strict=True):
                    for key in a.keys() - {"epoch_seconds", "val_seconds"}:
                        self.assertEqual(a[key], b[key], key)
                for key in ("test_l2", "test_h1", "best_epoch", "best_val"):
                    self.assertEqual(actual[key], expected[key])
                full = torch.load(self.root / (name + "_full") / "last.pt", weights_only=True)
                resumed = torch.load(output / "last.pt", weights_only=True)
                for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "rng_state"):
                    torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)

    def test_unchanged_sampling_and_rng(self):
        data = DarcyDataset(load_darcy_chunks(self.root), range(7), 2, 2)
        torch.manual_seed(0)
        expected = list(DataLoader(data, batch_size=3, shuffle=True))
        rng = torch.get_rng_state()
        torch.manual_seed(0)
        actual = list(DataLoader(data, batch_size=3, sampler=_TrainingSampler(data, None)))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_atomic_checkpoint_and_invalid_cache(self):
        path = self.root / "last.pt"
        save_checkpoint(path, {"epoch": 5})
        with patch("torch.save", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                save_checkpoint(path, {"epoch": 6})
        self.assertEqual(torch.load(path, weights_only=True), {"epoch": 5})
        self.assertEqual(len(list(self.root.glob("*last.pt*"))), 1)
        args = self.args(forward, "run", "--epochs", "1", "--scheduler", "constant",
                         "--cache-dir", str(self.root), "--no-progress")
        forward.train(args)
        run = json.loads((self.root / "run" / "run.json").read_text())
        cache = normalization_cache_path(self.root, run["dataset_id"], run["operator_ids"]["train"])
        cache.write_text("{")
        args.output_dir = str(self.root / "new")
        forward.train(args)
        self.assertEqual(json.loads(cache.read_text()), run["model_config"]["normalization"])
        self.assertNotIn("ETA", self.log.getvalue())

    def test_epoch_eta_includes_validation(self):
        with patch("utils.darcy_run.monotonic", side_effect=[0, 0, 2]):
            bar = Progress("Train", 4, True, validation_seconds=3)
            bar.update(1, {"l2": torch.tensor(1.), "h1": torch.tensor(2.)}, 2)
        self.assertIn("L2=0.5 H1=1 ETA 00:00:09", self.log.getvalue())
