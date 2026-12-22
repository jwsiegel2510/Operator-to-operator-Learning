"""Predict Darcy solutions from context pairs and a query forcing."""

import sys
from pathlib import Path

if not __package__:  # Allow direct execution from Colab or an editor.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.darcy_training import train_darcy, training_parser


def parse_args(argv=None):
    parser = training_parser(__doc__, "runs/fnosets")
    return parser.parse_args(argv)


def train(args):
    return train_darcy(args, inverse=False)


if __name__ == "__main__":
    train(parse_args())
