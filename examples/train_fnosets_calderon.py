"""Reconstruct scalar conductivity from a set of single-side Dirichlet and flux observations."""

import json
import sys
from functools import partial
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import FNOSetsCalderon
from utils.calderon_dataset import (CalderonDataset, add_probe_arguments, dirichlet_factor,
                                    fit_calderon_normalization, load_calderon_chunks)
from utils.darcy_losses import COEFFICIENT_LOSSES
from utils.darcy_run import dataset_id
from utils.darcy_training import train_operator, training_parser


def parse_args(argv=None):
    parser = training_parser(__doc__, "runs/fnosets_calderon")
    parser.set_defaults(data_dir="calderon_data")
    parser.add_argument("--approach", choices=FNOSetsCalderon.approaches, default="lift")
    parser.add_argument("--output-activation", choices=("identity", "softplus"), default="identity")
    add_probe_arguments(parser, training=True)
    return parser.parse_args(argv)


def train(args):
    operators, metadata = load_calderon_chunks(args.data_dir)
    probes = metadata["probes"].copy()
    for key, default in probes.items():
        value = getattr(args, key)
        if value is not None:
            if metadata["storage"] == "pairs" and value != default:
                raise ValueError(f"Cannot change {key} for stored pairs. Use matrix storage or regenerate.")
            probes[key] = value

    factor = None
    identity = dataset_id(args.data_dir, "calderon_chunk_*.pt")
    if metadata["storage"] == "matrix":
        factor = dirichlet_factor(metadata["boundary_grid"], **probes)
        # The effective distribution also determines normalization and resume compatibility.
        identity += json.dumps(probes, sort_keys=True)
    print(f"Calderón {args.approach}, {metadata['storage']} storage, {probes['d_distribution']} probes",
          flush=True)
    return train_operator(
        args, operators, identity, dataset_factory=partial(CalderonDataset, factor=factor),
        normalizer=partial(fit_calderon_normalization, factor=factor),
        model_class=FNOSetsCalderon, losses=COEFFICIENT_LOSSES,
        model_options=dict(approach=args.approach, output_activation=args.output_activation),
        metadata={**metadata, "training_probes": probes}, problem="calderon",
    )


if __name__ == "__main__":
    train(parse_args())
