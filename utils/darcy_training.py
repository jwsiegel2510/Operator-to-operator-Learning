"""Shared training loop and options for forward and inverse Darcy models."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models import FNOSets, FNOSetsInverse
from utils.darcy_dataset import DarcyDataset, load_darcy_chunks, split_operators
from utils.darcy_losses import COEFFICIENT_LOSSES, LOSSES


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Return the sample-weighted mean, including a possibly short last batch."""
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            target = batch.pop("y")
            prediction = model(**batch)
            if prediction.shape != target.shape:
                raise ValueError(f"Prediction {prediction.shape} does not match target {target.shape}")
            loss = loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Darcy loss")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * prediction.size(0)
    return total / len(loader.dataset)


def train_darcy(args, *, inverse):
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("epochs and lr must be positive")
    if args.scheduler == "cosine" and (args.epochs < 2 or not 0 <= args.min_lr <= args.lr):
        raise ValueError("Cosine scheduling needs at least two epochs and 0 <= min_lr <= lr")
    output_dir = Path(args.output_dir)
    checkpoint = output_dir / "best.pt"
    if any((output_dir / name).exists() for name in ("run.json", "metrics.json", "best.pt")):
        raise FileExistsError(f"Training outputs already exist in {output_dir}. Choose a fresh --output-dir.")

    torch.manual_seed(args.seed)
    operators = load_darcy_chunks(args.data_dir, args.coefficient_type if inverse else None)
    splits = split_operators(operators, args.seed, args.val_fraction, args.test_fraction)
    loaders = {}
    for name, ids in splits.items():
        training = name == "train"
        dataset = DarcyDataset(
            operators, ids, args.n_context, args.samples_per_operator,
            fixed_seed=None if training else args.seed, inverse=inverse,
        )
        loaders[name] = DataLoader(dataset, batch_size=args.batch_size, shuffle=training)
        print(f"{name}: {len(ids)} operators, {len(dataset)} samples", flush=True)

    model_config = dict(n_modes=tuple(args.n_modes), hidden_channels=args.hidden_channels,
                        encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers)
    if inverse:
        shape = operators[splits["train"][0]].a.shape[-2:]
        model_config.update(coefficient_type=args.coefficient_type, output_shape=tuple(shape))
        model = FNOSetsInverse(**model_config)
        loss_fn = COEFFICIENT_LOSSES[args.loss]
    else:
        model = FNOSets(**model_config)
        loss_fn = LOSSES[args.loss]
    model = model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        # The first and last training epochs use lr and min_lr respectively.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - 1, eta_min=args.min_lr)

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {"args": vars(args), "model_config": model_config, "operator_ids": splits}
    with (output_dir / "run.json").open("x") as stream:
        json.dump(config, stream, indent=2)

    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, loaders["train"], loss_fn, args.device, optimizer)
        val_loss = run_epoch(model, loaders["val"], loss_fn, args.device)
        history.append({"epoch": epoch, "lr": lr, "train": train_loss, "val": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_config": model_config, "model_state_dict": model.state_dict(),
                        "epoch": epoch, "loss": args.loss, "val_loss": val_loss}, checkpoint)
        print(f"Epoch {epoch}/{args.epochs} lr={lr:.6g} relative {args.loss.upper()} "
              f"train={train_loss:.6g} val={val_loss:.6g}", flush=True)
        if scheduler is not None and epoch < args.epochs:
            scheduler.step()

    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_loss = run_epoch(model, loaders["test"], loss_fn, args.device)
    metrics = {"loss": args.loss, "history": history, "best_epoch": best["epoch"],
               "best_val": best_val, "test": test_loss}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Best epoch {best['epoch']}, test relative {args.loss.upper()}={test_loss:.6g}")
    return metrics


def training_parser(description, output_dir):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", default="darcy_data")
    parser.add_argument("--output-dir", default=output_dir, help="Fresh directory for this run")
    parser.add_argument("--loss", type=str.lower, choices=LOSSES, default="l2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--scheduler", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Final learning rate for cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-context", type=int, default=8)
    parser.add_argument("--samples-per-operator", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-modes", type=int, nargs=2, default=(12, 12), metavar=("NX", "NY"))
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser
