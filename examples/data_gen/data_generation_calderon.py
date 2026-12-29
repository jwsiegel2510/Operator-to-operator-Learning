"""Generate single-side Dirichlet/Neumann pairs or full discrete DtN matrices."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.data_gen.dirichlet_neumann import (single_side_dirichlet_neumann_map,
                                                 single_side_dirichlet_neumann_matrix)
from examples.data_gen.random_sampling import sample_gaussian_gp_fft
from utils.calderon_dataset import add_probe_arguments, dirichlet_factor, sample_dirichlet
from utils.darcy_run import Progress, save_checkpoint


def _cpu(values):
    return torch.from_numpy(values if isinstance(values, np.ndarray) else values.get())


def generate_dataset(no_of_operators, no_of_examples=20, *, storage="matrix", boundary_grid=64,
                     a_variance=0.36, a_length_scale=0.15, d_distribution="sine", sine_modes=None,
                     spectral_decay=1.0, d_variance=1.0, d_length_scale=0.15, chunk_size=100,
                     batch_size=None, seed=0, device=None, output_dir="calderon_data", progress=True):
    """Store float32 fields. Each matrix acts on column vectors of interior boundary values."""
    m = boundary_grid
    if batch_size is None:
        batch_size = no_of_examples
    if storage not in ("pairs", "matrix"):
        raise ValueError("storage must be pairs or matrix")
    if min(no_of_operators, no_of_examples, batch_size, chunk_size) < 1 or seed < 0:
        raise ValueError("Counts must be positive and seed nonnegative")
    if (not math.isfinite(a_length_scale) or not math.isfinite(a_variance)
            or a_length_scale <= 0 or a_variance < 0):
        raise ValueError("Expected positive a_length_scale and nonnegative a_variance")
    probes = dict(d_distribution=d_distribution, sine_modes=sine_modes, spectral_decay=spectral_decay,
                  d_variance=d_variance, d_length_scale=d_length_scale)
    factor = dirichlet_factor(m, **probes)
    metadata = dict(storage=storage, boundary_grid=m, no_of_operators=no_of_operators, seed=seed,
                    a_variance=a_variance, a_length_scale=a_length_scale, probes=probes)
    if storage == "pairs":
        metadata["no_of_examples"] = no_of_examples
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.glob("calderon_chunk_*.pt")):
        raise FileExistsError(f"Calderón chunks already exist in {directory}. Choose a fresh directory.")

    paths = []
    for start in range(0, no_of_operators, chunk_size):
        end = min(no_of_operators, start + chunk_size)
        count = end - start
        bar = Progress(f"Generating {storage} for operators {start}–{end - 1}", count, progress)
        a = torch.empty(count, m + 2, m + 2, dtype=torch.float32)
        fields = {"a": a}
        if storage == "matrix":
            fields["dtn"] = torch.empty(count, m, m, dtype=torch.float32)
        else:
            fields["d"] = torch.empty(count, no_of_examples, m, dtype=torch.float32)
            fields["n"] = torch.empty_like(fields["d"])
        for i, index in enumerate(range(start, end)):
            # Independent streams keep a fixed across chunk sizes and both storage formats.
            _, _, g = sample_gaussian_gp_fft(
                m + 2, m + 2, dx=1 / (m + 1), dy=1 / (m + 1), variance=a_variance,
                length_scale=(a_length_scale, a_length_scale), seed=[seed, index])
            a[i] = torch.from_numpy(np.exp(g[0]))
            if not torch.isfinite(a[i]).all() or (a[i] <= 0).any():
                raise ValueError(f"Invalid lognormal coefficient for operator {index}")
            coefficient = a[i].numpy()
            if storage == "matrix":
                matrix = single_side_dirichlet_neumann_matrix(m, m, coefficient, device=device)
                fields["dtn"][i] = _cpu(matrix)
            else:
                rng = torch.Generator().manual_seed(seed + index)
                d = sample_dirichlet(factor, no_of_examples, rng)
                fields["d"][i] = d
                for j in range(0, no_of_examples, batch_size):
                    sl = slice(j, j + batch_size)
                    flux = single_side_dirichlet_neumann_map(d[sl].numpy(), coefficient, None, device=device)
                    fields["n"][i, sl] = _cpu(flux)
            bar.update(i + 1)
        if not all(torch.isfinite(value).all() for value in fields.values()):
            raise FloatingPointError(f"Nonfinite observations in chunk starting at {start}")
        path = directory / f"calderon_chunk_{start:06d}_{end:06d}.pt"
        save_checkpoint(path, dict(operator_start=start, operator_end=end, metadata=metadata, **fields))
        print(f"Saved {path} " + " ".join(f"{key}={tuple(v.shape)}" for key, v in fields.items()), flush=True)
        paths.append(path)
    return paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-of-operators", type=int, required=True)
    parser.add_argument("--storage", choices=("pairs", "matrix"), default="matrix")
    parser.add_argument("--no-of-examples", type=int, default=20, help="Pairs per operator in pairs storage")
    parser.add_argument("--boundary-grid", type=int, default=64, help="M interior edge nodes, a uses M+2 nodes")
    parser.add_argument("--a-variance", type=float, default=0.36, help="Variance of log conductivity")
    parser.add_argument("--a-length-scale", "--a-width", type=float, default=0.15)
    add_probe_arguments(parser)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--batch-size", type=int, help="Maximum simultaneous solves for stored pairs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default uses CuPy when available")
    parser.add_argument("--output-dir", default="calderon_data")
    return parser.parse_args(argv)


if __name__ == "__main__":
    generate_dataset(**vars(parse_args()))
