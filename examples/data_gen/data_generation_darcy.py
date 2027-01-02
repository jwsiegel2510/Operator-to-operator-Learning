"""Generate scalar or tensor Darcy training pairs on the unit square, grouped by coefficient."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.data_gen.darcy_solver_2d import _uniform_grid_solver_scalar_batch, _uniform_grid_solver_tensor_batch
from examples.data_gen.random_sampling import sample_gaussian_gp_fft, sample_scalar_diffusion, sample_tensor_diffusion
from utils.generation import add_generation_arguments, generate_chunks


def generate_dataset(no_of_operators, no_of_examples=40, *, a_grid=65, f_grid=32,
                     chunk_size=8, batch_size=None, output_dir="darcy_data", coefficient_type="scalar",
                     coefficient_distribution="discontinuous", a_variance=0.5, a_width=0.2,
                     f_variance=4.0, f_length_scale=0.4, width_rough=0.025, spread=3.0,
                     seed=0, device=None, resume=False, shard_index=0, num_shards=1):
    """Save float32 .pt chunks and return their paths.

    For C operators, scalar a has shape (C, a_grid, a_grid). Tensor a has shape
    (C, 3, a_grid, a_grid) in (a11, a22, a12) order. Both f and u have shape
    (C, no_of_examples, f_grid, f_grid). Global operator indices
    run from operator_start (inclusive) to operator_end (exclusive).

    batch_size limits the examples sampled and solved together per operator.
    By default all examples for one operator are solved in a single batch.

    a_variance and a_width control the Gaussian log-coefficient field(s).
    f_variance and f_length_scale control the forcing directly.
    """
    if coefficient_type not in ("scalar", "tensor"):
        raise ValueError("coefficient_type must be scalar or tensor")
    if coefficient_distribution not in ("smooth", "discontinuous"):
        raise ValueError("coefficient_distribution must be smooth or discontinuous")
    for name, value in (("a_variance", a_variance), ("f_variance", f_variance), ("spread", spread)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name, value in (("a_width", a_width), ("f_length_scale", f_length_scale),
                        ("width_rough", width_rough)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    tensor = coefficient_type == "tensor"
    sample_coefficient = sample_tensor_diffusion if tensor else sample_scalar_diffusion
    coefficient_shape = (3, a_grid, a_grid) if tensor else (a_grid, a_grid)
    if batch_size is None:
        batch_size = no_of_examples
    if a_grid < 2 or min(f_grid, no_of_operators, no_of_examples, chunk_size, batch_size) < 1:
        raise ValueError("a_grid must be at least 2, and all other sizes must be positive")

    if seed < 0:
        raise ValueError("seed must be nonnegative")
    metadata = dict(no_of_operators=no_of_operators, no_of_examples=no_of_examples, seed=seed,
                    a_grid=a_grid, f_grid=f_grid, coefficient_type=coefficient_type,
                    coefficient_distribution=coefficient_distribution, a_variance=a_variance,
                    a_width=a_width, f_variance=f_variance, f_length_scale=f_length_scale,
                    width_rough=width_rough, spread=spread)

    def make_fields(start, end, backend):
        a = np.empty((end - start, *coefficient_shape), dtype=np.float32)
        f = np.empty((end - start, no_of_examples, f_grid, f_grid), dtype=np.float32)
        u = np.empty_like(f)

        for i, index in enumerate(range(start, end)):
            # The forcing stream advances across batches, independently of the
            # number of random fields used for scalar or tensor coefficients.
            forcing_rng = np.random.default_rng([seed, index, 1])
            a[i] = sample_coefficient(
                a_grid, a_grid, distribution=coefficient_distribution, seed=[seed, index, 0],
                variance=a_variance, width_smooth=a_width, width_rough=width_rough, spread=spread,
            )
            # Solve in float64 using the same coefficient and forcing values we save.
            coefficient = a[i].astype(np.float64)
            for j in range(0, no_of_examples, batch_size):
                stop = min(j + batch_size, no_of_examples)
                _, _, fields = sample_gaussian_gp_fft(
                    f_grid, f_grid, dx=1.0 / f_grid, dy=1.0 / f_grid,
                    length_scale=(f_length_scale, f_length_scale), variance=f_variance,
                    n_samples=stop - j, seed=forcing_rng,
                )
                f[i, j:stop] = fields
                del fields  # Release the float64 batch before the solve.
                if tensor:
                    a11, a22, a12 = coefficient
                    solutions = _uniform_grid_solver_tensor_batch(a11, a12, a22, f[i, j:stop], device=backend)
                else:
                    solutions = _uniform_grid_solver_scalar_batch(coefficient, f[i, j:stop], device=backend)
                # CuPy arrays require an explicit transfer back to host memory.
                u[i, j:stop] = solutions if isinstance(solutions, np.ndarray) else solutions.get()

        return dict(a=torch.from_numpy(a), f=torch.from_numpy(f), u=torch.from_numpy(u))

    return generate_chunks("darcy", output_dir, metadata, chunk_size, make_fields,
                           device=device, resume=resume, shard_index=shard_index, num_shards=num_shards)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coefficient-type", choices=("scalar", "tensor"), default="scalar")
    parser.add_argument("--coefficient-distribution", choices=("smooth", "discontinuous"),
                        default="discontinuous")
    parser.add_argument("--a-variance", type=float, default=0.5, help="Variance before exponentiation")
    parser.add_argument("--a-width", type=float, default=0.2, help="Log-coefficient correlation length")
    parser.add_argument("--f-variance", type=float, default=4.0, help="Forcing variance")
    parser.add_argument("--f-length-scale", type=float, default=0.4, help="Forcing correlation length")
    parser.add_argument("--width-rough", type=float, default=0.025, help="Switching field correlation length")
    parser.add_argument("--spread", type=float, default=3.0, help="Log offset in each discontinuous regime")
    parser.add_argument("--no-of-operators", type=int, required=True)
    parser.add_argument("--no-of-examples", type=int, default=40, help="Forcing–solution pairs per operator")
    parser.add_argument("--a-grid", type=int, default=65, help="Coefficient nodes per axis, including boundaries")
    parser.add_argument("--f-grid", type=int, default=32, help="Interior nodes per axis for f and u")
    parser.add_argument("--chunk-size", type=int, default=8, help="Operators per .pt file")
    parser.add_argument("--batch-size", type=int, help="Examples solved together (default: all per operator)")
    parser.add_argument("--output-dir", type=Path, default=Path("darcy_data"))
    add_generation_arguments(parser)
    return parser.parse_args(argv)


if __name__ == "__main__":
    generate_dataset(**vars(parse_args()))
