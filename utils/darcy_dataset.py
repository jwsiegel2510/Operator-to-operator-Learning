"""Operator-level splitting and sampling for data_generation_darcy.py chunks."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import Dataset
from utils.darcy_run import Progress, load_statistics, write_json


class DarcyOperator(NamedTuple):
    a: torch.Tensor
    f: torch.Tensor
    u: torch.Tensor


def load_darcy_chunks(data_dir, coefficient_type=None):
    """Index memory-mapped tensor views by global operator ID without concatenating files."""
    if coefficient_type not in (None, "scalar", "tensor"):
        raise ValueError("coefficient_type must be scalar or tensor")
    operators = {}
    grid = None
    for path in sorted(Path(data_dir).glob("darcy_chunk_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        start, end = chunk["operator_start"], chunk["operator_end"]
        a, f, u = chunk["a"], chunk["f"], chunk["u"]
        # Keep generated scalar chunks unchanged. Also accept symmetric
        # matrices from the original FNOSets layout as three independent fields.
        if a.ndim == 5 and a.shape[-2:] == (2, 2):
            if not torch.allclose(a[..., 0, 1], a[..., 1, 0]):
                raise ValueError(f"Expected symmetric 2x2 coefficients in {path}")
            a = torch.stack((a[..., 0, 0], a[..., 1, 1], a[..., 0, 1]), dim=1)
        if a.ndim == 4 and a.size(1) == 1:
            a = a.squeeze(1)
        if a.ndim == 3:
            actual_type = "scalar"
        elif a.ndim == 4 and a.size(1) == 3:
            actual_type = "tensor"
        else:
            raise ValueError(f"Invalid coefficient shape {tuple(a.shape)} in {path}")
        if coefficient_type is not None and actual_type != coefficient_type:
            raise ValueError(f"Expected {coefficient_type} coefficients, found {actual_type} in {path}")
        coefficient_type = actual_type
        if (f.ndim != 4 or f.shape != u.shape or start >= end
                or a.size(0) != end - start or f.size(0) != end - start):
            raise ValueError(f"Inconsistent operator range or tensor shapes in {path}")
        if grid is not None and (f.shape[-2:], a.shape[-2:]) != grid:
            raise ValueError(f"Inconsistent forcing or coefficient grid in {path}")
        grid = f.shape[-2:], a.shape[-2:]
        for local, index in enumerate(range(start, end)):
            if index in operators:
                raise ValueError(f"Overlapping operator ID {index} in {path}")
            operators[index] = DarcyOperator(a[local], f[local], u[local])
    if not operators:
        raise FileNotFoundError(f"No darcy_chunk_*.pt files found in {data_dir}")
    return operators


def split_operators(operators, seed=0, val_fraction=0.1, test_fraction=0.1):
    """Return disjoint global IDs, keeping all observations of each operator together."""
    if not (0 < val_fraction and 0 < test_fraction and val_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    ids = sorted(operators)
    n_val = max(1, round(len(ids) * val_fraction))
    n_test = max(1, round(len(ids) * test_fraction))
    if n_val + n_test >= len(ids):
        raise ValueError("Need enough operators for nonempty train, validation and test splits")
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
    ids = [ids[i] for i in order.tolist()]
    return {"train": ids[n_val + n_test:], "val": ids[:n_val], "test": ids[n_val:n_val + n_test]}


def fit_normalization(operators, train_ids, *, inverse=False, cache_path=None, progress=False):
    """Fit global sample statistics once, streaming the training operators in file order."""
    fields = ("f", "u", "a") if inverse else ("f", "u")
    return cached_statistics(operators, train_ids, fields, field_statistics, cache_path, progress)


def field_statistics(operators, ids, field, progress):
    count = 0
    mean = m2 = 0.0
    bar = Progress(f"Normalizing {field}", len(ids), progress)
    for step, index in enumerate(ids, 1):
        values = getattr(operators[index], field)
        channels = values.size(0) if field == "a" and values.ndim == 3 else 1
        # Merge per-operator moments in double precision. Each coefficient
        # contributes once, regardless of how many pairs were generated.
        values = values.reshape(channels, -1).double()
        variance, local_mean = torch.var_mean(values, dim=1, correction=0)
        n = values.size(1)
        delta = local_mean - mean
        total = count + n
        mean = mean + delta * (n / total)
        m2 = m2 + variance * n + delta.square() * (count * n / total)
        count = total
        bar.update(step)
    if count < 2:
        raise ValueError(f"Need at least two training values for {field}")
    std = (m2 / (count - 1)).sqrt()
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise ValueError(f"Nonfinite training statistics for {field}")
    # A constant channel only needs centering.
    return {"mean": mean.tolist(), "std": torch.where(std > 0, std, 1.0).tolist()}


def cached_statistics(operators, train_ids, fields, compute, cache_path, progress):
    ids = sorted(train_ids)
    cached = {}
    if cache_path is not None and ids:
        a = operators[ids[0]].a
        cached = load_statistics(cache_path, a.size(0) if a.ndim == 3 else 1)
        hits = [field for field in fields if field in cached]
        if hits:
            print(f"Using cached training statistics for {', '.join(hits)}", flush=True)
    for field in fields:
        if field not in cached:
            cached[field] = compute(operators, ids, field, progress)
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    write_json(cache_path, cached)
                except OSError as error:
                    print(f"Could not cache normalization at {cache_path}: {error}", flush=True)
                    cache_path = None
    return {field: cached[field] for field in fields}


class DarcyDataset(Dataset):
    """Draw several context/query samples per operator per pass.

    Inverse samples use the coefficient as the target and require no query.
    Training draws fresh indices on every access. Set fixed_seed for repeatable
    validation or testing, independent of access order and the training RNG.
    """

    def __init__(self, operators, operator_ids, n_context=8, samples_per_operator=5,
                 *, fixed_seed=None, inverse=False):
        if n_context < 1 or samples_per_operator < 1:
            raise ValueError("n_context and samples_per_operator must be positive")
        self.operators = operators
        self.operator_ids = list(operator_ids)
        self.n_context = n_context
        self.samples_per_operator = samples_per_operator
        self.fixed_seed = fixed_seed
        self.inverse = inverse
        required = n_context if inverse else n_context + 1
        for index in self.operator_ids:
            if operators[index].f.size(0) < required:
                raise ValueError(f"Operator {index} needs at least {required} pairs")

    def __len__(self):
        return len(self.operator_ids) * self.samples_per_operator

    def __getitem__(self, index):
        operator_id = self.operator_ids[index // self.samples_per_operator]
        a, f, u = self.operators[operator_id]
        generator = None
        if self.fixed_seed is not None:
            generator = torch.Generator().manual_seed(self.fixed_seed + index)
        indices = torch.randperm(f.size(0), generator=generator)
        context = indices[:self.n_context] if self.inverse else indices[1:self.n_context + 1]
        sample = {
            "f_context": f[context].unsqueeze(1),
            "u_context": u[context].unsqueeze(1),
        }
        if self.inverse:
            sample["y"] = a.unsqueeze(0) if a.ndim == 2 else a
        else:
            query = indices[0]
            sample["f_query"] = f[query].unsqueeze(0)
            sample["y"] = u[query].unsqueeze(0)
        return sample
