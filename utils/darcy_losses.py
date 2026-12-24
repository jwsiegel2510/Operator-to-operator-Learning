"""Batch-mean relative losses for solutions and coefficients on the unit square."""

import torch
from neuralop.losses import H1Loss, LpLoss
from torch.nn.functional import pad


relative_l2 = LpLoss(d=2, p=2, reduction="mean")
_h1 = H1Loss(d=2, reduction="mean", periodic_in_x=False, periodic_in_y=False)


def relative_h1(prediction, target, *, boundary=0.0):
    """Restore the Dirichlet value in the same units as the interior field."""
    h, w = target.shape[-2:]
    if min(h, w) < 2:
        raise ValueError("H1 needs at least two interior nodes per axis for its boundary stencil")
    spacing = [1.0 / (h + 1), 1.0 / (w + 1)]
    return _h1(pad(prediction, (1, 1, 1, 1), value=boundary),
               pad(target, (1, 1, 1, 1), value=boundary),
               quadrature=spacing)


LOSSES = {"l2": relative_l2, "h1": relative_h1}


def _coefficient_norm(field, h1):
    """One spatial norm per operator, with Frobenius weights for tensor fields."""
    if field.size(1) == 3:
        # A symmetric matrix contains the off-diagonal component twice.
        field = field * field.new_tensor([1.0, 1.0, 2.0**0.5]).view(1, 3, 1, 1)
    if h1:
        # a already includes its boundary nodes and has no Dirichlet condition.
        h, w = field.shape[-2:]
        dx, dy = torch.gradient(field, spacing=(1 / (h - 1), 1 / (w - 1)), dim=(-2, -1))
        field = torch.cat((field, dx, dy), dim=1)
    return torch.linalg.vector_norm(field.flatten(1), dim=1)


def coefficient_l2(prediction, target):
    error = _coefficient_norm(prediction - target, False)
    return (error / (_coefficient_norm(target, False) + 1e-8)).mean()


def coefficient_h1(prediction, target):
    error = _coefficient_norm(prediction - target, True)
    return (error / (_coefficient_norm(target, True) + 1e-8)).mean()


COEFFICIENT_LOSSES = {"l2": coefficient_l2, "h1": coefficient_h1}
