"""Recovery and reproducibility across chunk boundaries and Slurm workers."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from examples.data_gen import data_generation_darcy as darcy
from examples.data_gen import data_generation_calderon as calderon
from utils.darcy_dataset import load_darcy_chunks
from utils.darcy_run import save_checkpoint
from utils.calderon_dataset import load_calderon_chunks


class TestGeneration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.settings = dict(no_of_operators=5, no_of_examples=3, seed=72, device="cpu",
                             batch_size=2, chunk_size=2)
        self.darcy = dict(self.settings, a_grid=9, f_grid=4, coefficient_distribution="smooth")

    def test_darcy_sampling_is_independent_of_layout(self):
        for kind in ("scalar", "tensor"):
            for distribution in ("smooth", "discontinuous"):
                with self.subTest(kind=kind, distribution=distribution):
                    out = self.root / kind / distribution
                    args = dict(self.darcy, no_of_operators=2, coefficient_type=kind,
                                coefficient_distribution=distribution)
                    darcy.generate_dataset(**args, output_dir=out)
                    darcy.generate_dataset(**dict(args, batch_size=3, chunk_size=1), output_dir=out / "new")
                    first, second = load_darcy_chunks(out), load_darcy_chunks(out / "new")
                    for index, (a, f, u) in first.items():
                        torch.testing.assert_close(a, second[index].a, rtol=0, atol=0)
                        torch.testing.assert_close(f, second[index].f, rtol=0, atol=0)
                        torch.testing.assert_close(u, second[index].u)
                        self.assertFalse(torch.equal(f[0], f[2]))
                        if kind == "tensor":
                            self.assertFalse(torch.equal(a[0], a[1]))
                    self.assertFalse(torch.equal(first[0].a, first[1].a))
        darcy.generate_dataset(**dict(args, seed=73), output_dir=self.root / "other")
        other = load_darcy_chunks(self.root / "other")
        self.assertFalse(torch.equal(first[0].a, other[0].a))
        self.assertFalse(torch.equal(first[0].f, other[0].f))

    def test_sharded_generation_and_resume(self):
        for problem, generator, settings, load in (
            ("darcy", darcy, self.darcy, load_darcy_chunks),
            ("pairs", calderon, dict(self.settings, boundary_grid=4, storage="pairs"), load_calderon_chunks),
            ("matrix", calderon, dict(self.settings, boundary_grid=4, storage="matrix"), load_calderon_chunks),
        ):
            with self.subTest(problem=problem):
                directory = self.root / problem
                generate = generator.generate_dataset
                single = generate(**settings, output_dir=directory / "reference")
                odd = generate(**settings, output_dir=directory, num_shards=2, shard_index=1)
                self.assertEqual(len(odd), 1)
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    load(directory)
                with self.assertRaisesRegex(ValueError, "seed"):
                    generate(**dict(settings, seed=9), output_dir=directory, num_shards=2, shard_index=0)
                even = generate(**settings, output_dir=directory, num_shards=2, shard_index=0)
                self.assertEqual(len(even), 2)
                load(directory)
                with self.assertRaises(FileExistsError):
                    generate(**settings, output_dir=directory)
                even[-1].unlink()  # Simulate an interrupted run, including a partial file.
                (directory / ".unfinished.pt.tmp").write_bytes(b"partial")
                with patch("utils.generation.save_checkpoint", wraps=save_checkpoint) as save:
                    paths = generate(**settings, output_dir=directory, resume=True)
                    self.assertEqual(save.call_count, 1)
                for p, ref in zip(paths, single):
                    actual, expected = torch.load(p, weights_only=True), torch.load(ref, weights_only=True)
                    self.assertEqual(actual.pop("metadata"), expected.pop("metadata"))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                with patch("utils.generation.save_checkpoint", side_effect=AssertionError("rewrite")):
                    generate(**settings, output_dir=directory, resume=True)
                with self.assertRaisesRegex(ValueError, "seed"):
                    generate(**dict(settings, seed=73), output_dir=directory, resume=True)
                paths[0].write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "Cannot resume"):
                    generate(**settings, output_dir=directory, resume=True)
                self.assertEqual(paths[0].read_bytes(), b"broken")

    def test_metadata_and_payload_checks(self):
        paths = darcy.generate_dataset(**self.darcy, output_dir=self.root)
        chunk = torch.load(paths[1], weights_only=True)
        for field, replacement in (("operator_end", 6), ("a", chunk["a"][:1]),
                                   ("f", chunk["f"].double()), ("metadata", dict(chunk["metadata"], seed=8))):
            torch.save(dict(chunk, **{field: replacement}), paths[1])
            with self.assertRaises(ValueError):
                load_darcy_chunks(self.root)
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                darcy.generate_dataset(**self.darcy, output_dir=self.root, resume=True)
        chunk["u"][0, 0, 0, 0] = float("nan")
        torch.save(chunk, paths[1])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            darcy.generate_dataset(**self.darcy, output_dir=self.root, resume=True)

    def test_interrupted_darcy_solve(self):
        with patch.object(darcy, "_uniform_grid_solver_scalar_batch", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                darcy.generate_dataset(**self.darcy, output_dir=self.root)
        self.assertFalse(list(self.root.glob("*.pt")))
        with patch.object(darcy, "_uniform_grid_solver_scalar_batch",
                          wraps=darcy._uniform_grid_solver_scalar_batch) as solve:
            darcy.generate_dataset(**self.darcy, output_dir=self.root, resume=True)
        self.assertTrue(all(call.kwargs["device"] == "cpu" for call in solve.call_args_list))

    def test_invalid_workers_and_explicit_cuda(self):
        for options in (dict(seed=-1), dict(shard_index=-1), dict(num_shards=0),
                        dict(num_shards=2, shard_index=2), dict(num_shards=4), dict(device="cuda:-1")):
            with self.assertRaises(ValueError):
                darcy.generate_dataset(**dict(self.darcy, **options), output_dir=self.root)
        with patch("examples.data_gen.darcy_solver_2d.gpu_available", return_value=False):
            for generator in (darcy, calderon):
                with self.assertRaisesRegex(RuntimeError, "CuPy"):
                    generator.generate_dataset(1, output_dir=self.root, device="cuda")
        self.assertFalse(list(self.root.iterdir()))

    def test_visible_gpu_index_is_scoped_to_generation(self):
        cupy = MagicMock()
        cupy.cuda.runtime.getDeviceCount.return_value = 2
        context = cupy.cuda.Device.return_value
        with patch.dict(sys.modules, cupy=cupy), \
                patch("examples.data_gen.darcy_solver_2d.gpu_available", return_value=True), \
                patch.object(darcy, "_uniform_grid_solver_scalar_batch", side_effect=KeyboardInterrupt) as solve:
            with self.assertRaisesRegex(ValueError, "visible"):
                darcy.generate_dataset(1, device="cuda:2", output_dir=self.root)
            with self.assertRaises(KeyboardInterrupt):
                darcy.generate_dataset(1, device="cuda:1", output_dir=self.root)
            cupy.cuda.Device.assert_called_once_with(1)
            context.__enter__.assert_called_once()
            context.__exit__.assert_called_once()
            self.assertEqual(solve.call_args.kwargs["device"], "cuda")
