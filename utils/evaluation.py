"""Reproduce held-out FNOSets predictions from a training output directory."""

import json
import random
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset

from models import FNOSets, FNOSetsCalderon, FNOSetsInverse
from utils.calderon_dataset import (CalderonDataset, dirichlet_factor, load_calderon_chunks,
                                    sample_dirichlet)
from utils.darcy_dataset import DarcyDataset, load_darcy_chunks
from utils.darcy_losses import COEFFICIENT_LOSSES, LOSSES
from utils.darcy_run import Progress, dataset_id


@dataclass
class Prediction:
    """One physical prediction, with CPU tensors in (channel, x, y) order."""

    task: str
    operator_id: int
    draw: int
    n_context: int
    target: torch.Tensor
    prediction: torch.Tensor
    l2: float
    h1: float
    query: Optional[torch.Tensor] = None
    coefficient: Optional[torch.Tensor] = None


@dataclass
class TestSummary:
    """Keep only scores and one spatial error map when scanning a large split."""

    task: str
    indices: list
    l2: torch.Tensor
    h1: torch.Tensor
    mean_absolute_error: torch.Tensor
    baseline_l2: Optional[torch.Tensor] = None
    baseline_h1: Optional[torch.Tensor] = None

    def ranked_index(self, percentile, metric="l2"):
        """Return the original test index nearest the requested error percentile."""
        if not 0 <= percentile <= 100 or metric not in ("l2", "h1"):
            raise ValueError("Use a percentile from 0 to 100 and metric l2 or h1")
        order = getattr(self, metric).argsort()
        return self.indices[order[round((len(order) - 1) * percentile / 100)].item()]


def _load_model(directory, config, device):
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    options = checkpoint["model_config"]
    # JSON represents checkpoint tuples as lists.
    if json.loads(json.dumps(options)) != config["model_config"]:
        raise ValueError(f"Model settings in best.pt and run.json differ in {directory}")
    if "approach" in options:
        task, model_class = "calderon", FNOSetsCalderon
    elif "coefficient_type" in options:
        task, model_class = "inverse", FNOSetsInverse
    else:
        task, model_class = "forward", FNOSets
    model = model_class(**options)
    model.load_state_dict(checkpoint["model_state_dict"])
    return task, model.to(device).eval(), checkpoint["epoch"]


def _scores(task, prediction, target):
    """Vectorize the same batch-mean metrics used by training over singleton batches."""
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction {prediction.shape} does not match target {target.shape}")
    metrics = LOSSES if task == "forward" else COEFFICIENT_LOSSES

    def score(x, y):
        return torch.stack([metrics[key](x[None], y[None]) for key in ("l2", "h1")])

    return torch.vmap(score)(prediction, target)


class EvaluationRun:
    """The best validation checkpoint and the original deterministic test dataset."""

    def __init__(self, run_dir, data_dir=None, device=None):
        self.directory = Path(run_dir)
        self.config = json.loads((self.directory / "run.json").read_text())
        args = self.config["args"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.task, self.model, self.epoch = _load_model(self.directory, self.config, self.device)
        metrics = self.directory / "metrics.json"
        self.metrics = json.loads(metrics.read_text()) if metrics.exists() else {}

        data_dir = Path(data_dir or args["data_dir"])
        ids = self.config["operator_ids"]["test"]
        settings = dict(n_context=args["n_context"], samples_per_operator=args["samples_per_operator"],
                        fixed_seed=args["seed"])
        if self.task == "calderon":
            operators, metadata = load_calderon_chunks(data_dir)
            identity = dataset_id(data_dir, "calderon_chunk_*.pt")
            if metadata["storage"] == "matrix":
                probes = self.config["data_metadata"]["training_probes"]
                settings["factor"] = dirichlet_factor(metadata["boundary_grid"], **probes)
                identity += json.dumps(probes, sort_keys=True)
            dataset = CalderonDataset
        else:
            operators = load_darcy_chunks(data_dir, self.config["model_config"].get("coefficient_type"))
            identity = dataset_id(data_dir)
            dataset = DarcyDataset
            settings["inverse"] = self.task == "inverse"
        if self.config.get("dataset_id", identity) != identity:
            raise ValueError("Dataset differs from run.json. Select the original training chunks.")
        self.test = dataset(operators, ids, **settings)

    def index(self, operator_id, draw=0):
        """Map a global test operator ID and zero-based draw to a full dataset index."""
        if operator_id not in self.test.operator_ids:
            raise ValueError(f"Operator {operator_id} is outside the test split")
        if not 0 <= draw < self.test.samples_per_operator:
            raise ValueError(f"Draw must be between 0 and {self.test.samples_per_operator - 1}")
        return self.test.operator_ids.index(operator_id) * self.test.samples_per_operator + draw

    def random_indices(self, count=3, seed=0):
        """Pick one random test draw per distinct operator, up to the split size."""
        rng = random.Random(seed)
        size = len(self.test.operator_ids)
        draws = self.test.samples_per_operator
        return [i * draws + rng.randrange(draws) for i in rng.sample(range(size), min(count, size))]

    def _sample(self, index, count=None):
        """Get at least count pairs, preserving the original draw as a prefix."""
        if not 0 <= index < len(self.test):
            raise IndexError(f"Test index must be between 0 and {len(self.test) - 1}")
        if count is None or count <= self.test.n_context:
            return self.test[index]
        if self.task == "calderon" and self.test.factor is not None:
            # Changing torch.randn's shape can change even the first probe. Retain
            # the original K draws and append independent probes for larger sets.
            sample = self.test[index]
            extra = count - self.test.n_context
            op_id = self.test.operator_ids[index // self.test.samples_per_operator]
            rng = torch.Generator().manual_seed(self.test.fixed_seed + len(self.test) + index)
            d = sample_dirichlet(self.test.factor, extra, rng)
            n = d @ self.test.operators[op_id].dtn.T
            sample["d_context"] = torch.cat((sample["d_context"], d[:, None]))
            sample["n_context"] = torch.cat((sample["n_context"], n[:, None]))
            return sample
        # Stored pairs use a fixed permutation, with the query first for forward Darcy.
        expanded = copy(self.test)
        expanded.n_context = count
        sample = expanded[index]
        key = "d_context" if self.task == "calderon" else "f_context"
        if sample[key].size(0) < count:
            raise ValueError(f"Too few stored pairs for {count} context examples")
        return sample

    @torch.inference_mode()
    def _predict(self, model, index, sample, count):
        inputs = {k: (v[:count] if k.endswith("_context") else v)[None].to(self.device)
                  for k, v in sample.items() if k != "y"}
        prediction = model(**inputs).cpu()
        target = sample["y"]
        l2, h1 = _scores(self.task, prediction, target[None])[0].tolist()
        position, draw = divmod(index, self.test.samples_per_operator)
        op_id = self.test.operator_ids[position]
        a = self.test.operators[op_id].a if self.task == "forward" else None
        if a is not None and a.ndim == 2:
            a = a[None]
        return Prediction(self.task, op_id, draw, count, target, prediction[0], l2, h1,
                          sample.get("f_query"), a)

    def predict(self, index):
        return self._predict(self.model, index, self._sample(index), self.test.n_context)

    def context_sweep(self, index, sizes):
        """Vary only the prefix length of a single set of observations."""
        sizes = sorted(set(sizes))
        if not sizes or sizes[0] < 1:
            raise ValueError("Specify positive context sizes")
        sample = self._sample(index, max(sizes))
        return {k: self._predict(self.model, index, sample, k) for k in sizes}

    def compare(self, index, other_runs):
        """Apply other checkpoints to this exact input, including synthetic probes."""
        sample = self._sample(index)
        first = self._predict(self.model, index, sample, self.test.n_context)
        results = {self.directory.name: first}
        for label, path in other_runs.items():
            if label in results:
                raise ValueError(f"Duplicate comparison label {label}")
            directory = Path(path)
            config = json.loads((directory / "run.json").read_text())
            if not self.config.get("dataset_id") or config.get("dataset_id") != self.config["dataset_id"]:
                raise ValueError("Comparison requires matching datasets and probe settings")
            if first.operator_id not in config["operator_ids"]["test"]:
                raise ValueError("Selected operator must be held out in every run")
            task, model, _ = _load_model(directory, config, self.device)
            if task != self.task:
                raise ValueError("Compare runs of the same task")
            results[label] = self._predict(model, index, sample, self.test.n_context)
            del model
        return results

    def _training_mean(self):
        """Training-only pixelwise baseline, streaming one operator at a time."""
        total = 0
        count = 0
        for op_id in sorted(self.config["operator_ids"]["train"]):
            op = self.test.operators[op_id]
            if self.task == "forward":
                total += op.u.sum(dim=0, keepdim=True, dtype=torch.float64)
                count += len(op.u)
            else:
                total += op.a.double()
                count += 1
        return (total / count).float()

    @torch.inference_mode()
    def evaluate(self, indices=None, batch_size=4, baseline=False, progress=True):
        """Score a subset or the entire test split without retaining predictions."""
        indices = list(range(len(self.test)) if indices is None else indices)
        if not indices or min(indices) < 0 or max(indices) >= len(self.test):
            raise ValueError("Select one or more valid test indices")
        loader = DataLoader(Subset(self.test, indices), batch_size=batch_size)
        mean = self._training_mean().to(self.device) if baseline else None
        scores, reference = [], []
        absolute_error = 0
        bar = Progress("Evaluating", len(loader), progress)
        for step, batch in enumerate(loader, 1):
            target = batch.pop("y").to(self.device)
            prediction = self.model(**{k: v.to(self.device) for k, v in batch.items()})
            scores.append(_scores(self.task, prediction, target).cpu())
            absolute_error += (prediction - target).abs().sum(0)
            if baseline:
                reference.append(_scores(self.task, mean.expand_as(target), target).cpu())
            bar.update(step)
        l2, h1 = torch.cat(scores).T
        baseline_scores = torch.cat(reference).T if baseline else (None, None)
        return TestSummary(self.task, indices, l2, h1, (absolute_error / len(indices)).cpu(),
                           *baseline_scores)
