"""Check saved test draws, physical errors and Matplotlib output on small CPU runs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from examples import train_fnosets_calderon as calderon
from examples import train_fnosets_darcy as forward
from examples import train_fnosets_inverse_darcy as inverse
from examples.data_gen.data_generation_calderon import generate_dataset
from utils import plotting
from utils.evaluation import EvaluationRun


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.addCleanup(plt.close, "all")

    def train(self, script, data, name, *extra):
        args = script.parse_args([
            "--data-dir", str(data), "--output-dir", str(self.root / name),
            "--device", "cpu", "--no-progress", "--epochs", "1", "--seed", "42",
            "--samples-per-operator", "2", "--test-fraction", "0.3", "--batch-size", "3",
            "--n-context", "2", "--n-modes", "2", "2", "--hidden-channels", "4",
            "--encoder-layers", "1", "--decoder-layers", "1", *extra,
        ])
        metrics = script.train(args)
        run = EvaluationRun(args.output_dir, device="cpu")
        self.assertFalse(run.model.training)
        self.assertEqual(run.epoch, metrics["best_epoch"])
        self.assertEqual(len(run.test), 4)
        summary = run.evaluate(batch_size=3, baseline=True, progress=False)
        for key in ("l2", "h1"):
            self.assertAlmostEqual(getattr(summary, key).mean().item(), metrics["test_" + key], places=5)
        self.assertTrue(torch.isfinite(summary.baseline_h1).all())
        return run

    def darcy(self, tensor=False):
        shape = (7, 3, 5, 5) if tensor else (7, 5, 5)
        torch.save(dict(a=torch.rand(shape) + 1, f=torch.randn(7, 6, 4, 4), u=torch.randn(7, 6, 4, 4),
                        operator_start=0, operator_end=7), self.root / "darcy_chunk_0.pt")

    def test_darcy_predictions_rankings_and_figures(self):
        self.darcy()
        for script in (forward, inverse):
            name = "forward" if script is forward else "inverse"
            run = self.train(script, self.root, name)
            self.assertEqual(run.task, name)
            index = run.index(run.test.operator_ids[1], 1)
            self.assertEqual(index, 3)
            self.assertEqual(len(run.random_indices(10)), 2)
            result = run.predict(index)
            torch.testing.assert_close(result.target, run.test[index]["y"])
            sweep = run.context_sweep(index, [1, 2, 5])
            torch.testing.assert_close(result.prediction, sweep[2].prediction)
            torch.testing.assert_close(sweep[1].query, sweep[5].query)
            with self.assertRaises(ValueError):
                run.context_sweep(index, [7])
            with self.assertRaises(ValueError):
                run.index(run.config["operator_ids"]["train"][0])
            summary = run.evaluate([3, 0], progress=False)
            self.assertAlmostEqual(summary.h1[0].item(), result.h1, places=5)
            self.assertEqual(summary.ranked_index(100), [3, 0][summary.l2.argmax().item()])
            expected = torch.stack([(r.prediction - r.target).abs()
                                    for r in (result, run.predict(0))]).mean(0)
            torch.testing.assert_close(summary.mean_absolute_error, expected)
            fig = plotting.plot_prediction(result, show_inputs=True)
            images = [ax.images[0] for ax in fig.axes if ax.images]
            self.assertEqual(images[-3].get_clim(), images[-2].get_clim())
            truth = result.target[0].numpy().T
            np.testing.assert_allclose(images[-3].get_array(), np.pad(truth, 1) if name == "forward" else truth)
            for chart in (fig, plotting.plot_history(run.metrics), plotting.plot_cross_section(result),
                          plotting.plot_error_distribution(summary), plotting.plot_mean_error(summary)):
                chart.canvas.draw()
                plt.close(chart)
        self.darcy()
        with self.assertRaisesRegex(ValueError, "Dataset differs"):
            EvaluationRun(run.directory, device="cpu")

    def test_tensor_and_relocated_data(self):
        self.darcy(tensor=True)
        run = self.train(inverse, self.root, "tensor", "--coefficient-type", "tensor")
        moved = self.root / "moved"
        moved.mkdir()
        (self.root / "darcy_chunk_0.pt").rename(moved / "darcy_chunk_0.pt")
        result = EvaluationRun(run.directory, moved, "cpu").predict(1)
        self.assertEqual(result.prediction.shape, (3, 5, 5))
        fig = plotting.plot_prediction(result)
        self.assertEqual(sum(len(ax.images) for ax in fig.axes), 9)
        fig.savefig(self.root / "tensor.pdf")

    def test_calderon_probes_comparison_and_depth(self):
        for storage in ("pairs", "matrix"):
            data = self.root / storage
            generate_dataset(7, 5, boundary_grid=6, storage=storage, device="cpu",
                             output_dir=data, seed=7)
            extra = ["--d-distribution", "gaussian"] if storage == "matrix" else []
            run = self.train(calderon, data, storage + "-lift", *extra)
            other = self.train(calderon, data, storage + "-1d", "--approach", "1d", *extra)
            sweep = run.context_sweep(3, [1, 2, 5])
            torch.testing.assert_close(run.predict(3).prediction, sweep[2].prediction)
            results = run.compare(3, {"1d": other.directory})
            torch.testing.assert_close(results["1d"].prediction, other.predict(3).prediction)
            fig = plotting.plot_comparison(results)
            self.assertEqual(len(fig.axes[0].lines), 1)
            fig.savefig(self.root / "comparison.png")
            plotting.plot_depth_error(run.metrics).canvas.draw()
            config = other.config
            config["operator_ids"]["test"] = []
            (other.directory / "run.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "held out"):
                run.compare(3, {"1d": other.directory})
