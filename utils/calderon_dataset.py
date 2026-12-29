"""Single-side Calderón observation sampling and operator-level datasets."""

import math
from pathlib import Path
from typing import NamedTuple, Optional

import torch
from torch.utils.data import Dataset

from utils.darcy_dataset import cached_statistics, field_statistics
from utils.darcy_run import Progress


def add_probe_arguments(parser, *, training=False):
    """Matrix training inherits generation defaults unless explicitly overridden."""
    parser.add_argument("--d-distribution", choices=("sine", "gaussian"),
                        default=None if training else "sine")
    parser.add_argument("--sine-modes", type=int, help="Number of sine modes (default: all boundary nodes)")
    parser.add_argument("--spectral-decay", type=float, default=None if training else 1.0,
                        help="Standard deviation of sine coefficient k is k^(-spectral_decay)")
    parser.add_argument("--d-variance", type=float, default=None if training else 1.0,
                        help="Variance of Gaussian boundary data")
    parser.add_argument("--d-length-scale", type=float, default=None if training else 0.15,
                        help="Correlation length of Gaussian boundary data")


def dirichlet_factor(m, d_distribution="sine", sine_modes=None, spectral_decay=1.0,
                     d_variance=1.0, d_length_scale=0.15):
    """F for a zero-mean probe d = F z with z standard normal, on x_j=j/(m+1)."""
    if m < 2 or not all(math.isfinite(v) for v in (spectral_decay, d_variance, d_length_scale)):
        raise ValueError("Need at least two boundary nodes and finite probe parameters")
    if spectral_decay < 0 or d_variance <= 0 or d_length_scale <= 0:
        raise ValueError("Use nonnegative spectral decay and positive Gaussian variance and length scale")
    if sine_modes is None:
        sine_modes = m
    if not 1 <= sine_modes <= m:
        raise ValueError("sine_modes must be between 1 and boundary_grid")
    x = torch.arange(1, m + 1, dtype=torch.float64) / (m + 1)
    if d_distribution == "sine":
        k = torch.arange(1, sine_modes + 1, dtype=torch.float64)
        return (torch.sin(torch.pi * x[:, None] * k) * k.pow(-spectral_decay)).float()
    if d_distribution == "gaussian":
        # Sample the interior nodal values. Both families use zero corners via sine interpolation.
        delta = (x[:, None] - x) / d_length_scale
        covariance = d_variance * torch.exp(-0.5 * delta.square())
        eig, vectors = torch.linalg.eigh(covariance)
        # The symmetric root is independent of eigenvector signs.
        return ((vectors * eig.clamp_min(0).sqrt()) @ vectors.T).float()
    raise ValueError("d_distribution must be sine or gaussian")


def sample_dirichlet(factor, count, generator=None):
    return torch.randn(count, factor.size(1), generator=generator, dtype=factor.dtype) @ factor.T


class CalderonOperator(NamedTuple):
    a: torch.Tensor
    d: Optional[torch.Tensor] = None
    n: Optional[torch.Tensor] = None
    dtn: Optional[torch.Tensor] = None


def load_calderon_chunks(data_dir):
    """Read memory-mapped operator views and their common generation metadata."""
    operators = {}
    metadata = None
    for path in sorted(Path(data_dir).glob("calderon_chunk_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if metadata is None:
            metadata = chunk["metadata"]
        if chunk["metadata"] != metadata:
            raise ValueError(f"Inconsistent Calderón metadata in {path}")
        start, end = chunk["operator_start"], chunk["operator_end"]
        size, m = end - start, metadata["boundary_grid"]
        a = chunk["a"]
        if start < 0 or size < 1 or a.shape != (size, m + 2, m + 2):
            raise ValueError(f"Invalid operator range or coefficient shape in {path}")
        if metadata["storage"] == "pairs":
            d, n = chunk["d"], chunk["n"]
            if d.shape != (size, metadata["no_of_examples"], m) or n.shape != d.shape:
                raise ValueError(f"Inconsistent boundary pairs in {path}")
        elif metadata["storage"] == "matrix":
            dtn = chunk["dtn"]
            if dtn.shape != (size, m, m):
                raise ValueError(f"Invalid DtN matrix shape in {path}")
        else:
            raise ValueError("storage must be pairs or matrix")
        for local, index in enumerate(range(start, end)):
            if index in operators:
                raise ValueError(f"Overlapping operator ID {index} in {path}")
            if metadata["storage"] == "pairs":
                operators[index] = CalderonOperator(a[local], d[local], n[local])
            else:
                operators[index] = CalderonOperator(a[local], dtn=dtn[local])
    if not operators:
        raise FileNotFoundError(f"No calderon_chunk_*.pt files found in {data_dir}")
    if sorted(operators) != list(range(metadata["no_of_operators"])):
        raise ValueError("Incomplete Calderón dataset. Check for missing chunks.")
    return operators, metadata


class CalderonDataset(Dataset):
    """Draw stored pairs without replacement or synthesize fresh pairs from a stored map."""

    def __init__(self, operators, operator_ids, n_context=8, samples_per_operator=5,
                 *, factor=None, fixed_seed=None):
        if min(n_context, samples_per_operator) < 1:
            raise ValueError("n_context and samples_per_operator must be positive")
        self.operators = operators
        self.operator_ids = list(operator_ids)
        self.n_context = n_context
        self.samples_per_operator = samples_per_operator
        self.fixed_seed = fixed_seed
        self.factor = factor
        for index in self.operator_ids:
            op = operators[index]
            if op.dtn is None:
                if op.d.size(0) < n_context:
                    raise ValueError(f"Operator {index} needs at least {n_context} stored pairs")
            elif factor is None or factor.size(0) != op.dtn.size(1):
                raise ValueError("Matrix storage requires a matching Dirichlet factor")

    def __len__(self):
        return len(self.operator_ids) * self.samples_per_operator

    def __getitem__(self, index):
        op = self.operators[self.operator_ids[index // self.samples_per_operator]]
        rng = None if self.fixed_seed is None else torch.Generator().manual_seed(self.fixed_seed + index)
        if op.dtn is None:
            selected = torch.randperm(op.d.size(0), generator=rng)[:self.n_context]
            d, n = op.d[selected], op.n[selected]
        else:
            d = sample_dirichlet(self.factor, self.n_context, rng)
            n = d @ op.dtn.T
        return {"d_context": d[:, None], "n_context": n[:, None], "y": op.a[None]}


def fit_calderon_normalization(operators, train_ids, *, factor=None, cache_path=None, progress=False):
    """Scale zero-mean boundary data without centering away the linear DtN relation."""
    def statistics(operators, ids, field, progress):
        if field == "a":
            return field_statistics(operators, ids, field, progress)
        bar = Progress(f"Normalizing {field}", len(ids), progress)
        total = count = 0
        if factor is not None:
            # For d = F z, E||d||² = ||F||_F² and E||n||² = ||DtN F||_F².
            # This uses the exact distribution, independent of context size and RNG.
            basis = factor.double()
            if field == "d":
                total = basis.square().sum()
                count = basis.size(0)
                bar.update(len(ids))
            else:
                for step, index in enumerate(ids, 1):
                    total += (operators[index].dtn.double() @ basis).square().sum()
                    count += basis.size(0)
                    bar.update(step)
        else:
            for step, index in enumerate(ids, 1):
                values = getattr(operators[index], field)
                total += values.double().square().sum()
                count += values.numel()
                bar.update(step)
        rms = math.sqrt(total / count)
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError(f"Invalid RMS for boundary field {field}")
        return {"mean": [0.0], "std": [rms]}

    return cached_statistics(operators, train_ids, ("d", "n", "a"), statistics, cache_path, progress)
