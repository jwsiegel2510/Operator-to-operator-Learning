# Author: Jonathan Siegel
#
# Contains utility functions for plotting two-dimensional functions.

import numpy as np


# Function for plotting the solution.
def plot_values(Xval, Yval, solution):
  """A function which plots the solution evaluated on a grid.
  
  Args:
    Xval: An array of x-coordinates
    Yval: An array of y-cordinates
    solution: An array of solution values
  """
  import matplotlib.pyplot as plt
  from matplotlib import cm

  fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
  surf = ax.plot_trisurf(Xval, Yval, solution, cmap=cm.coolwarm,
                       linewidth=0, antialiased=False)
  plt.show()


# FNOSets figures use CPU tensors in (channel, x, y) order. Return figures
# so the same code works with Colab's inline display and headless exports.

def _subplots(*args, **kwargs):
    # utils.__init__ also imports this module during headless data generation.
    import matplotlib.pyplot as plt
    return plt.subplots(*args, **kwargs)


def _fields(task, channels):
    if channels == 3:
        return ["a₁₁", "a₂₂", "a₁₂"]
    return ["u"] if task == "forward" else ["a"]


def _image(ax, values, title, *, grid="coefficient", limits=None, error=False, edge=False):
    values = np.asarray(values)
    if grid == "solution":
        # The solver stores only interior values. Restore the zero Dirichlet boundary.
        values = np.pad(values, 1)
    # Place pixel centers at the actual nodes. Forcing values are interior only.
    nx, ny = values.shape
    sign = 1 if grid == "forcing" else -1
    dx, dy = sign * 0.5 / (nx + sign), sign * 0.5 / (ny + sign)
    lo, hi = limits if limits is not None else (values.min(), values.max())
    cmap = "magma" if error else "viridis"
    if not error and lo < 0 < hi:
        hi = max(-lo, hi)
        lo, cmap = -hi, "RdBu_r"
    image = ax.imshow(values.T, origin="lower", interpolation="nearest",
                      extent=(dx, 1 - dx, dy, 1 - dy), cmap=cmap, vmin=lo, vmax=hi)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1),
           title=title, xlabel="x", ylabel="y")
    if edge:
        ax.axhline(0, color="deepskyblue", lw=3, clip_on=False, zorder=4)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def plot_prediction(result, *, show_inputs=False):
    """Compare truth, prediction and absolute error for all output components."""
    return plot_comparison({"": result}, show_inputs=show_inputs)


def plot_comparison(results, *, show_inputs=False):
    """Plot labeled predictions of the same target with shared per-component limits."""
    first = next(iter(results.values()))
    for result in results.values():
        if ((result.task, result.operator_id, result.draw) != (first.task, first.operator_id, first.draw)
                or not np.array_equal(result.target, first.target)):
            raise ValueError("Comparison requires predictions of the same test target")
    edge = first.task == "calderon"
    grid = "solution" if first.task == "forward" else "coefficient"
    fields = _fields(first.task, len(first.target))
    inputs = []
    if show_inputs and first.task == "forward":
        inputs = [(a, name, "coefficient") for a, name in
                  zip(first.coefficient, _fields("inverse", len(first.coefficient)))]
        inputs.append((first.query[0], "Query forcing", "forcing"))
    rows, cols = len(results) * len(fields), 3 + len(inputs)
    fig, axes = _subplots(rows, cols, figsize=(4 * cols, 3.75 * rows + 0.5),
                             squeeze=False, layout="constrained")
    heading = {"forward": "Darcy forward", "inverse": "Darcy inverse",
               "calderon": "Calderón · blue line marks the observed edge"}[first.task]
    fig.suptitle(f"{heading}   |   Operator {first.operator_id} · draw {first.draw}", fontsize=14)
    for channel, field in enumerate(fields):
        truth = first.target[channel].numpy()
        predictions = [r.prediction[channel].numpy() for r in results.values()]
        lo = min(a.min() for a in [truth, *predictions])
        hi = max(a.max() for a in [truth, *predictions])
        if grid == "solution":
            lo, hi = min(0, lo), max(0, hi)
        max_error = max(np.abs(p - truth).max() for p in predictions)
        for i, ((label, result), prediction) in enumerate(zip(results.items(), predictions)):
            row = axes[i * len(fields) + channel]
            for ax, (value, title, kind) in zip(row, inputs):
                _image(ax, value, title, grid=kind)
            tag = f"{label} · " if label and label != result.n_context else ""
            _image(row[-3], truth, f"True {field}", limits=(lo, hi), grid=grid, edge=edge)
            _image(row[-2], prediction, f"{tag}K = {result.n_context}\nPredicted {field}",
                   limits=(lo, hi), grid=grid, edge=edge)
            _image(row[-1], np.abs(prediction - truth),
                   f"Absolute error\nL2 {result.l2:.4g} · H1 {result.h1:.4g}",
                   limits=(0, max_error), grid=grid, error=True, edge=edge)
    return fig


def plot_cross_section(result, x=0.5):
    """Compare profiles at the nearest x grid point, increasing y from the bottom."""
    if not 0 <= x <= 1:
        raise ValueError("x must be in [0, 1]")
    fields = _fields(result.task, len(result.target))
    fig, axes = _subplots(1, len(fields), figsize=(5 * len(fields), 3.4),
                             squeeze=False, layout="constrained")
    for i, name in enumerate(fields):
        ax = axes[0, i]
        curves = np.stack([result.target[i], result.prediction[i]])
        if result.task == "forward":
            curves = np.pad(curves, ((0, 0), (1, 1), (1, 1)))
        ix = round(x * (curves.shape[1] - 1))
        y = np.linspace(0, 1, curves.shape[2])
        ax.plot(y, curves[0, ix], label="Truth")
        ax.plot(y, curves[1, ix], "--", label="Prediction")
        ax.set(xlabel="y", ylabel=name, title=f"Profile at x = {ix / (curves.shape[1] - 1):.3f}")
        ax.legend()
    return fig


def plot_history(metrics):
    """Show physical training and validation errors, with the selected epoch."""
    rows = metrics["history"]
    selected = metrics.get("loss", "l2")
    keys = [key for key in ("l2", "h1") if f"train_{key}" in rows[0]] or [selected]
    fig, axes = _subplots(1, len(keys), figsize=(5 * len(keys), 3.5),
                             squeeze=False, layout="constrained")
    for ax, key in zip(axes[0], keys):
        for split, label in (("train", "Training"), ("val", "Validation")):
            column = f"{split}_{key}" if f"{split}_{key}" in rows[0] else split
            ax.plot([row["epoch"] for row in rows], [row[column] for row in rows],
                    marker="." if len(rows) < 20 else None, label=label)
        if "best_epoch" in metrics:
            ax.axvline(metrics["best_epoch"], ls="--", color="0.45", label="Best checkpoint")
        ax.set(xlabel="Epoch", ylabel=f"Relative {key.upper()} error", yscale="log")
        ax.grid(alpha=0.2)
        ax.legend()
    return fig


def plot_error_distribution(summary):
    fig, axes = _subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, key in zip(axes, ("l2", "h1")):
        scores = getattr(summary, key).numpy()
        ax.hist(scores, bins="auto", alpha=0.8)
        ax.axvline(scores.mean(), color="C1", label=f"Mean {scores.mean():.4g}")
        ax.axvline(np.median(scores), color="C2", ls="--", label=f"Median {np.median(scores):.4g}")
        baseline = getattr(summary, "baseline_" + key)
        if baseline is not None:
            ax.axvline(baseline.mean().item(), color="0.3", ls=":",
                       label=f"Mean-field baseline {baseline.mean():.4g}")
        ax.set(xlabel=f"Relative {key.upper()} error", ylabel="Predictions")
        ax.legend()
    return fig


def plot_mean_error(summary):
    values = summary.mean_absolute_error
    fields = _fields(summary.task, len(values))
    fig, axes = _subplots(1, len(fields), figsize=(4 * len(fields), 3.7),
                             squeeze=False, layout="constrained")
    for ax, name, value in zip(axes[0], fields, values):
        _image(ax, value, f"Mean absolute error in {name}", error=True, limits=(0, value.max().item()),
               grid="solution" if summary.task == "forward" else "coefficient",
               edge=summary.task == "calderon")
    return fig


def plot_depth_error(metrics):
    """Plot the pooled test L2 profile saved during Calderón training."""
    error = metrics["test_l2_by_depth"]
    fig, ax = _subplots(figsize=(6, 3.4), layout="constrained")
    ax.plot(np.linspace(0, 1, len(error)), error)
    ax.set(xlabel="Distance from the observed edge (y)", ylabel="Pooled relative L2 error",
           title="Calderón test error by depth", xlim=(0, 1))
    ax.grid(alpha=0.25)
    return fig


def plot_context_errors(sweep, training_size):
    """Relative errors on a single test draw as observations are added."""
    fig, ax = _subplots(figsize=(6, 3.4), layout="constrained")
    for key in ("l2", "h1"):
        ax.plot(list(sweep), [getattr(r, key) for r in sweep.values()], "o-", label=key.upper())
    ax.axvline(training_size, color="0.5", ls="--", label="Training context size")
    ax.set(xlabel="Context pairs", ylabel="Relative error", title="One held-out example")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig
