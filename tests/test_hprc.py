"""Exercise the Grace wrappers locally without a scheduler, GPU or network."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from examples.data_gen import data_generation_calderon, data_generation_darcy
from examples import train_fnosets_darcy, train_fnosets_inverse_darcy, train_fnosets_calderon

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("bash"), "Slurm scripts require Bash")
class TestGraceJobs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        venv = self.root / "fnosets/environments/grace"
        scripts = venv / "bin"
        scripts.mkdir(parents=True)
        (venv / "modules.txt").write_text("Python/test:CUDA/test\n")
        # Capture one argument per line so tests also cover spaces in paths.
        for name, command in {
            "module": "exit 0",
            "nvidia-smi": "exit 0",
            "python": 'printf "%s\\n" "$@" > "$SCRATCH/argv"',
            "sbatch": ('echo "$APPROACH $PROBES $*" >> "$SCRATCH/jobs"\n'
                       'env > "$SCRATCH/$(basename "${!#}").env"\necho "123;grace"'),
        }.items():
            path = scripts / name
            path.write_text("#!/bin/bash\n" + command + "\n")
            path.chmod(0o700)
        self.env = dict(PATH=f"{scripts}:/usr/bin:/bin", SCRATCH=str(self.root), SLURM_JOB_ID="1",
                        SLURM_SUBMIT_DIR=str(ROOT), SBATCH_ACCOUNT="test")

    def script(self, name, **options):
        return subprocess.run(["bash", ROOT / "hprc" / name], cwd=ROOT, env={**self.env, **options},
                              check=True, capture_output=True, text=True)

    def args(self, name, module, **options):
        self.script(f"grace/{name}.slurm", **options)
        invocation, target, *args = (self.root / "argv").read_text().splitlines()
        self.assertEqual((invocation, target), ("-m", module.__name__))
        parsed = module.parse_args(args)
        self.assertEqual(parsed.device, "cuda")
        return parsed

    def test_array_and_pilot_paths(self):
        for name, module, train in (
            ("darcy", data_generation_darcy, train_fnosets_darcy),
            ("calderon", data_generation_calderon, train_fnosets_calderon),
        ):
            args = self.args(f"generate_{name}", module, GEN_RESUME="1", SLURM_ARRAY_TASK_ID="1",
                             SLURM_ARRAY_TASK_COUNT="2", SLURM_ARRAY_TASK_MAX="1", DATA_TAG="test data")
            self.assertEqual((args.shard_index, args.num_shards, args.resume), (1, 2, True))
            task = "forward" if name == "darcy" else "calderon"
            cfg = self.args(f"train_{task}", train, DATA_TAG="test data")
            self.assertEqual(Path(cfg.data_dir), Path(args.output_dir))
            self.assertEqual((cfg.n_context, cfg.epochs, cfg.loss), (8, 5, "h1"))
        inverse = self.args("train_inverse", train_fnosets_inverse_darcy, COEFFICIENT_TYPE="tensor",
                            TRAIN_RESUME="1", CHECKPOINT_EVERY="50")
        self.assertEqual((inverse.coefficient_type, inverse.resume, inverse.checkpoint_every),
                         ("tensor", True, 50))
        with self.assertRaises(subprocess.CalledProcessError):
            self.script("grace/generate_darcy.slurm", SLURM_ARRAY_TASK_MIN="1")

    def test_benchmarks_wait_for_complete_generation(self):
        for task, count in (("darcy", 2), ("calderon", 6)):
            jobs = self.root / "jobs"
            jobs.write_text("")
            self.script(f"experiments/{task}_benchmark.sh")
            generation, *training = jobs.read_text().splitlines()
            self.assertIn("--array=0-3%2", generation)
            self.assertEqual(len(training), count)
            self.assertTrue(all("--dependency=afterok:123 " in job for job in training))
            if task == "calderon":
                self.assertEqual({tuple(job.split()[:2]) for job in training},
                                 {(a, p) for a in ("lift", "1d", "matrix") for p in ("sine", "gaussian")})

    def test_darcy_128_benchmark(self):
        self.script("experiments/darcy_benchmark_128.sh")
        generation, forward, inverse = (self.root / "jobs").read_text().splitlines()
        self.assertIn("--array=0-3%2", generation)
        self.assertIn("--time=02:00:00", generation)

        def submitted_args(name, module):
            # Replay each submitted job with the environment passed to sbatch.
            env = (self.root / f"{name}.slurm.env").read_text().splitlines()
            return self.args(name, module, **dict(line.split("=", 1) for line in env))

        data = submitted_args("generate_darcy", data_generation_darcy)
        self.assertEqual((data.a_grid, data.f_grid), (128, 128))
        self.assertEqual((data.no_of_operators, data.no_of_examples, data.chunk_size), (1000, 20, 50))
        tag = "benchmark-1000-128"
        self.assertEqual(Path(data.output_dir), self.root / "fnosets/datasets/darcy" / tag)
        for job, task, module in ((forward, "forward", train_fnosets_darcy),
                                  (inverse, "inverse", train_fnosets_inverse_darcy)):
            self.assertIn("--dependency=afterok:123 ", job)
            self.assertIn("--kill-on-invalid-dep=yes", job)
            cfg = submitted_args(f"train_{task}", module)
            self.assertEqual(Path(cfg.data_dir), Path(data.output_dir))
            self.assertEqual(Path(cfg.output_dir), self.root / "fnosets/runs" / task / tag)
            self.assertEqual((cfg.epochs, cfg.hidden_channels, cfg.n_context, cfg.batch_size, cfg.loss),
                             (3, 128, 8, 8, "h1"))
