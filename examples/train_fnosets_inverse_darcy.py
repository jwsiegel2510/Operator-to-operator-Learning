"""Recover scalar or symmetric tensor coefficients from Darcy pairs."""

import sys
from pathlib import Path

if not __package__:  # Allow direct execution from Colab or an editor.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.darcy_training import train_darcy, training_parser


def parse_args(argv=None):
    parser = training_parser(__doc__, "runs/fnosets_inverse")
    parser.add_argument("--coefficient-type", choices=("scalar", "tensor"), default="scalar")
    parser.add_argument("--output-activation", choices=("identity", "softplus"), default="identity",
                        help="Use identity for unconstrained outputs or softplus for positive "
                             "scalars and positive definite tensors")
    return parser.parse_args(argv)


def train(args):
    return train_darcy(args, inverse=True)


if __name__ == "__main__":
    train(parse_args())
