"""Evaluate forward FNOSets with increasing context sizes and mismatched operators."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import FNOSets
from utils.darcy_dataset import load_darcy_chunks


def context_indices(n_pairs, max_size, generator):
    """Row q is a random ordering of candidates excluding query q."""
    rows = []
    for q in range(n_pairs):
        order = torch.randperm(n_pairs - 1, generator=generator)[:max_size]
        rows.append(order + (order >= q))
    return torch.stack(rows)


def encode_pairs(model, operator, batch_size, device):
    # Each example is encoded independently before mean pooling. Encoding
    # singleton sets lets us reuse each pair across queries, sizes and draws.
    return torch.cat([
        model.encode_context(f[:, None, None].to(device), u[:, None, None].to(device))
        for f, u in zip(operator.f.split(batch_size), operator.u.split(batch_size))
    ])


def compare(model, query_features, target, matched, mismatched):
    """Compare predictions on identical queries, normalized by each target norm."""
    features = torch.cat((matched, mismatched))
    queries = torch.cat((query_features, query_features))
    good, bad = model.decoder(torch.cat((features, queries), dim=1)).chunk(2)
    scale = target.flatten(1).norm(dim=1) + 1e-8

    def relative(field):
        return field.flatten(1).norm(dim=1) / scale

    correct = relative(good - target)
    wrong = relative(bad - target)
    return torch.stack((correct, wrong, wrong - correct, relative(bad - good)), dim=1)


METRICS = ("matched_l2", "mismatched_l2", "delta_l2", "prediction_change")


@torch.inference_mode()
def evaluate(model, operators, splits, sizes, repeats, batch_size, device, seed, output):
    """Write one row per query, draw and size. Report means over predictions."""
    model.eval()
    sizes = sorted(set(sizes))
    if not sizes or min(sizes) < 1 or min(repeats, batch_size) < 1:
        raise ValueError("Context sizes, repeats and batch size must be positive")
    ids = [i for split in ("train", "val", "test") for i in splits[split]]
    if sorted(ids) != sorted(operators):
        raise ValueError("Data operator IDs do not match the saved run.json splits")
    if len(splits["train"]) < 2:
        raise ValueError("Experiment C needs at least two distinct training operators")
    if max(sizes) >= min(op.f.size(0) for op in operators.values()):
        raise ValueError("Each operator needs at least max(context_sizes) + 1 pairs")

    rng = torch.Generator().manual_seed(seed)
    totals = defaultdict(lambda: torch.zeros(len(METRICS), dtype=torch.float64))
    counts = defaultdict(int)
    with Path(output).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "operator_id", "query", "repeat", "donor_id", "n_context", *METRICS])
        for split in ("train", "val", "test"):
            for i in splits[split]:
                op = operators[i]
                pairs = encode_pairs(model, op, batch_size, device)
                queries = torch.cat([model.f_query_encoder(f[:, None].to(device))
                                     for f in op.f.split(batch_size)])
                targets = op.u[:, None].to(device)
                # Only borrow from training, even on singleton validation/test splits.
                donors = [j for j in splits["train"] if j != i]
                for draw in range(repeats):
                    if draw % len(donors) == 0:
                        order = torch.randperm(len(donors), generator=rng).tolist()
                    j = donors[order[draw % len(donors)]]
                    other = encode_pairs(model, operators[j], batch_size, device)
                    n = len(pairs)
                    own_idx = context_indices(n, max(sizes), rng).to(device)
                    other_idx = torch.stack([torch.randperm(len(other), generator=rng)[:max(sizes)]
                                             for _ in range(n)]).to(device)
                    for start in range(0, n, batch_size):
                        b = slice(start, start + batch_size)
                        # Nested prefixes keep the smaller sets inside larger sets.
                        for k in sizes:
                            own = pairs[own_idx[b, :k]].mean(dim=1)
                            wrong = other[other_idx[b, :k]].mean(dim=1)
                            values = compare(model, queries[b], targets[b], own, wrong).cpu()
                            totals[split, k] += values.double().sum(dim=0)
                            counts[split, k] += len(values)
                            for q, row in enumerate(values.tolist(), start):
                                writer.writerow([split, i, q, draw, j, k, *row])

    print("split   context   predictions   matched    mismatched   delta     prediction_change")
    for (split, k), total in totals.items():
        count = counts[split, k]
        means = total / count
        print(f"{split:6} {k:8d} {count:13d}   " + "    ".join(f"{v:9.5f}" for v in means))
    print(f"Per-query results saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Contains run.json and best.pt")
    parser.add_argument("--data-dir", help="Override the training data path if the chunks moved")
    parser.add_argument("--context-sizes", nargs="+", type=int, default=[1, 2, 4, 8, 16, 24, 32])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Queries per evaluation batch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Default: context_eval.csv in the run directory")
    args = parser.parse_args()

    run = json.loads((args.run_dir / "run.json").read_text())
    checkpoint = torch.load(args.run_dir / "best.pt", weights_only=True, map_location="cpu")
    if "coefficient_type" in checkpoint["model_config"]:
        parser.error("Expected a forward FNOSets checkpoint")
    model = FNOSets(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    operators = load_darcy_chunks(args.data_dir or run["args"]["data_dir"])
    print(f"Evaluating best validation checkpoint from epoch {checkpoint['epoch']}", flush=True)
    evaluate(model.to(args.device), operators, run["operator_ids"], args.context_sizes,
             args.repeats, args.batch_size, args.device, args.seed,
             args.output or args.run_dir / "context_eval.csv")


if __name__ == "__main__":
    main()
