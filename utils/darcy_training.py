"""Shared training loop and options for Darcy and Calderón models."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import monotonic

import torch
from neuralop.training import AdamW
from torch.utils.data import DataLoader, RandomSampler

from models import FNOSets, FNOSetsInverse
from utils.darcy_dataset import DarcyDataset, fit_normalization, load_darcy_chunks, split_operators
from utils.darcy_losses import COEFFICIENT_LOSSES, LOSSES
from utils.darcy_run import (Progress, dataset_id, duration, normalization_cache_path,
                             save_checkpoint, write_json)


def run_epoch(model, loader, losses, device, optimizer=None, objective=None, *,
              bar=None, previous=None, checkpoint_every=0, checkpoint=None, report_depth=False):
    """Average errors over predictions, including any batches saved before interruption."""
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in losses}
    depth_error = depth_energy = 0
    if training:
        totals["objective"] = 0.0
    offset = samples = 0
    if previous:
        offset, samples = previous["batch"], previous["samples"]
        totals = {key: value.to(device) for key, value in previous["totals"].items()}
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, offset + 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            target = batch.pop("y")
            prediction = model(**batch)
            if prediction.shape != target.shape:
                raise ValueError(f"Prediction {prediction.shape} does not match target {target.shape}")
            if training:
                loss = objective(model.normalize(prediction, model.output_field),
                                 model.normalize(target, model.output_field))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                totals["objective"] += loss.detach() * prediction.size(0)
            with torch.no_grad():
                for name, metric in losses.items():
                    totals[name] += metric(prediction, target) * prediction.size(0)
                if report_depth:
                    # The observed edge is y=0. Pool squared norms over samples, channels and x.
                    depth_error += (prediction - target).square().sum(dim=(0, 1, 2))
                    depth_energy += target.square().sum(dim=(0, 1, 2))
            samples += prediction.size(0)
            if bar:
                bar.update(step, totals, samples)
            if checkpoint_every and step % checkpoint_every == 0 and step < offset + len(loader):
                checkpoint({"batch": step, "samples": samples, "totals": totals})
    means = torch.stack(list(totals.values())) / samples
    if not torch.isfinite(means).all():
        raise FloatingPointError("Nonfinite metrics")
    result = dict(zip(totals, means.tolist()))
    if report_depth:
        result["l2_by_depth"] = (depth_error / depth_energy.clamp_min(1e-12)).sqrt().tolist()
    return result


class _TrainingSampler:
    """Keep the usual DataLoader shuffle order so we can resume it without replaying examples."""

    def __init__(self, dataset, previous):
        self.dataset = dataset
        self.order = previous["order"] if previous else None
        self.skip = previous["samples"] if previous else 0

    def __iter__(self):
        if self.order is None:
            self.order = list(RandomSampler(self.dataset))
        return iter(self.order[self.skip:])

    def __len__(self):
        return len(self.dataset) - self.skip


def _resume_state(directory, args, dataset, splits):
    path = directory / "last.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Resuming needs last.pt with optimizer state. "
                                "An evaluation-only best.pt cannot resume training.")
    print(f"Loading training state from {path}", flush=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved = state["config"]
    if saved["dataset_id"] != dataset or saved["operator_ids"] != splits:
        task = "Calderón" if hasattr(args, "approach") else "Darcy"
        raise ValueError(f"Cannot resume with different {task} chunks or operator splits")
    # Paths can change when a Colab session restores a local copy from Drive.
    ignored = {"data_dir", "output_dir", "device", "resume", "checkpoint_every",
               "progress", "cache_dir", "cache_normalization"}
    if args.scheduler == "constant" and args.epochs >= saved["args"]["epochs"]:
        ignored.add("epochs")
    changed = [key for key in set(saved["args"]) | set(vars(args)) if key not in ignored
               and saved["args"].get(key) != vars(args).get(key)]
    if changed:
        raise ValueError(f"Incompatible resume arguments: {', '.join(sorted(changed))}. "
                         "Reuse the original training settings in run.json.")
    if state["history"] and not (directory / "best.pt").is_file():
        raise FileNotFoundError("Keep best.pt alongside last.pt for evaluation when resuming")
    return state


def _restore(state, model, optimizer, scheduler, device):
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    torch.set_rng_state(state["rng_state"])
    if torch.device(device).type == "cuda" and state["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng_state"], device)


def train_darcy(args, *, inverse):
    operators = load_darcy_chunks(args.data_dir, args.coefficient_type if inverse else None)
    options = {}
    if inverse:
        shape = next(iter(operators.values())).a.shape[-2:]
        options.update(coefficient_type=args.coefficient_type, output_shape=tuple(shape),
                       output_activation=args.output_activation)
    return train_operator(
        args, operators, dataset_id(args.data_dir),
        dataset_factory=partial(DarcyDataset, inverse=inverse),
        normalizer=partial(fit_normalization, inverse=inverse),
        model_class=FNOSetsInverse if inverse else FNOSets, model_options=options,
        losses=COEFFICIENT_LOSSES if inverse else LOSSES,
    )


def train_operator(args, operators, dataset, *, dataset_factory, normalizer, model_class,
                   model_options, losses, metadata=None, problem="darcy"):
    """Use identical operator splits, metrics, monitoring and recovery for each task."""
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("epochs and lr must be positive")
    if args.checkpoint_every < 0:
        raise ValueError("checkpoint-every must be nonnegative")
    if args.scheduler == "cosine" and (args.epochs < 2 or not 0 <= args.min_lr <= args.lr):
        raise ValueError("Cosine scheduling needs at least two epochs and 0 <= min_lr <= lr")
    output_dir = Path(args.output_dir)
    checkpoint = output_dir / "best.pt"
    outputs = ("run.json", "metrics.json", "best.pt", "last.pt")
    if not args.resume and any((output_dir / name).exists() for name in outputs):
        raise FileExistsError(f"Training outputs already exist in {output_dir}. "
                              "Use --resume or choose a fresh --output-dir.")

    torch.manual_seed(args.seed)
    splits = split_operators(operators, args.seed, args.val_fraction, args.test_fraction)
    resume = _resume_state(output_dir, args, dataset, splits) if args.resume else None
    datasets = {}
    for name, ids in splits.items():
        datasets[name] = dataset_factory(
            operators, ids, args.n_context, args.samples_per_operator,
            fixed_seed=None if name == "train" else args.seed,
        )
        print(f"{name}: {len(ids)} operators, {len(datasets[name])} samples", flush=True)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size)

    normalization = None
    if resume:
        normalization = resume["config"]["model_config"]["normalization"]
    elif args.normalize:
        print("Preparing global training statistics...", flush=True)
        cache = None
        if args.cache_normalization:
            directory = args.cache_dir or Path(args.data_dir) / ".fnosets-cache"
            cache = normalization_cache_path(directory, dataset, splits["train"])
        normalization = normalizer(operators, splits["train"], cache_path=cache, progress=args.progress)
    model_config = dict(n_modes=tuple(args.n_modes), hidden_channels=args.hidden_channels,
                        encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers,
                        channel_mlp_expansion=args.channel_mlp_expansion, normalization=normalization)
    model_config.update(model_options)
    # Keep sampling identical across Calderón models with different parameter counts.
    with torch.random.fork_rng(devices=[], enabled=problem == "calderon"):
        model = model_class(**model_config)
    objective = losses[args.loss]
    if normalization and model.output_field == "u" and args.loss == "h1":
        # The physical solution is zero at the boundary, even after centering.
        u = normalization["u"]
        objective = partial(objective, boundary=-u["mean"][0] / u["std"][0])
    model = model.to(args.device)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        # The first and last training epochs use lr and min_lr respectively.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - 1, eta_min=args.min_lr)

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {"args": vars(args).copy(), "model_config": model_config, "operator_ids": splits,
              "optimizer": "neuralop.training.AdamW", "dataset_id": dataset}
    if metadata is not None:
        config["data_metadata"] = metadata
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {params:,}", flush=True)
    config["trainable_parameters"] = params
    history = []
    previous = None
    if resume:
        _restore(resume, model, optimizer, scheduler, args.device)
        history = resume["history"]
        previous = resume["partial_epoch"]
        print(f"Restored last.pt after {len(history)} epochs and "
              f"{previous['batch'] if previous else 0} additional batches", flush=True)
        del resume  # Release the CPU copy of the model and optimizer.
    if args.resume:
        write_json(output_dir / "run.json", config)
    else:
        # Protect a fresh run if another job claimed this directory during setup.
        with (output_dir / "run.json").open("x") as stream:
            json.dump(config, stream, indent=2)

    def save_latest(partial_epoch=None):
        cuda = torch.device(args.device).type == "cuda"
        save_checkpoint(output_dir / "last.pt", {
            "config": config, "epoch": len(history), "history": history,
            "partial_epoch": partial_epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(args.device) if cuda else None,
        })

    best_row = min(history, key=lambda row: row["val"], default=None)

    def current_metrics():
        return {"loss": args.loss, "history": history, "best_epoch": best_row["epoch"],
                "best_val": best_row["val"], "best_val_l2": best_row["val_l2"],
                "best_val_h1": best_row["val_h1"]}

    for epoch in range(len(history) + 1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        label = f"Epoch {epoch}/{args.epochs}"
        print(f"{label} lr={lr:.6g}", flush=True)
        started = monotonic()
        if previous:
            started -= previous["elapsed"]
        sampler = _TrainingSampler(datasets["train"], previous)
        # A second iterator for a partial epoch must not advance the restored context RNG.
        loader = DataLoader(datasets["train"], batch_size=args.batch_size, sampler=sampler,
                            generator=torch.Generator() if previous else None)
        offset = previous["batch"] if previous else 0
        bar = Progress(f"{label} Train", offset + len(loader), args.progress, initial=offset,
                       validation_batches=len(val_loader),
                       validation_seconds=history[-1]["val_seconds"] if history else None)

        def save_partial(progress):
            print(f"\n{label} saving last.pt at batch {progress['batch']}", flush=True)
            save_latest({**progress, "order": sampler.order, "elapsed": monotonic() - started})

        train = run_epoch(model, loader, losses, args.device, optimizer, objective,
                          bar=bar, previous=previous, checkpoint_every=args.checkpoint_every,
                          checkpoint=save_partial)
        previous = None
        val_started = monotonic()
        val = run_epoch(model, val_loader, losses, args.device,
                        bar=Progress(f"{label} Validation", len(val_loader), args.progress))
        finished = monotonic()
        val_loss = val[args.loss]
        history.append({"epoch": epoch, "lr": lr, "train": train[args.loss], "val": val_loss,
                        "train_objective": train["objective"], "train_l2": train["l2"],
                        "train_h1": train["h1"], "val_l2": val["l2"], "val_h1": val["h1"],
                        "epoch_seconds": finished - started, "val_seconds": finished - val_started})
        print(f"{label} saving checkpoints...", flush=True)
        if best_row is None or val_loss < best_row["val"]:
            best_row = history[-1]
            save_checkpoint(checkpoint, {"model_config": model_config, "model_state_dict": model.state_dict(),
                                         "epoch": epoch, "loss": args.loss, "val_loss": val_loss,
                                         "val_l2": val["l2"], "val_h1": val["h1"]})
        if scheduler is not None and epoch < args.epochs:
            scheduler.step()
        save_latest()
        write_json(output_dir / "metrics.json", current_metrics())
        print(f"{label} duration={duration(finished - started)} lr={lr:.6g} "
              f"{args.loss.upper()} objective={train['objective']:.6g} "
              f"train L2={train['l2']:.6g} H1={train['h1']:.6g} "
              f"val L2={val['l2']:.6g} H1={val['h1']:.6g}", flush=True)

    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_start = monotonic()
    test = run_epoch(model, test_loader, losses, args.device, report_depth=problem == "calderon",
                     bar=Progress("Test", len(test_loader), args.progress))
    metrics = {**current_metrics(), "test": test[args.loss], "test_l2": test["l2"], "test_h1": test["h1"]}
    if problem == "calderon":
        metrics["test_l2_by_depth"] = test["l2_by_depth"]
        metrics["test_seconds_per_sample"] = (monotonic() - test_start) / len(test_loader.dataset)
        metrics["trainable_parameters"] = params
    if torch.device(args.device).type == "cuda":
        metrics["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(args.device)
        print(f"Peak GPU memory allocated by PyTorch: {metrics['peak_gpu_bytes'] / 2**30:.2f} GiB")
    write_json(output_dir / "metrics.json", metrics)
    print(f"Best epoch {best['epoch']}, test relative L2={test['l2']:.6g} H1={test['h1']:.6g}")
    return metrics


def training_parser(description, output_dir):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", default="darcy_data")
    parser.add_argument("--output-dir", default=output_dir, help="Fresh directory, or existing run with --resume")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt in --output-dir")
    parser.add_argument("--checkpoint-every", type=int, default=0, metavar="BATCHES",
                        help="Also save last.pt every N training batches (default: epoch boundaries only)")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True,
                        help="Show progress bars, running errors and ETA")
    parser.add_argument("--cache-normalization", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse global training statistics for identical data and training IDs")
    parser.add_argument("--cache-dir", help="Normalization cache (default: DATA_DIR/.fnosets-cache)")
    parser.add_argument("--loss", type=str.lower, choices=LOSSES, default="l2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--scheduler", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Final learning rate for cosine")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="neuralop AdamW weight decay")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Standardize inputs and training targets using global training statistics")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-context", type=int, default=8)
    parser.add_argument("--samples-per-operator", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-modes", type=int, nargs=2, default=(12, 12), metavar=("NX", "NY"))
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--channel-mlp-expansion", type=float, default=2.0,
                        help="Hidden width multiplier for each FNO block's channel MLP")
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser
