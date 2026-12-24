# Operator-to-operator Learning

FNOSets predicts the solution of a 2D Darcy problem given a query forcing and
a set of forcing–solution pairs from the same unknown operator. The coefficient
`a` identifies the operator in the data and is never an input to the model.

## Run a Darcy experiment

Use the repository root and a Python environment with the dependencies in
`requirements.txt`. The implementation was tested with neuraloperator 2.0.0.

Generate data once, or point the training commands at existing Darcy chunks.

```bash
python -m examples.data_gen.data_generation_darcy \
    --no-of-operators 100 --no-of-examples 40 --output-dir darcy_data
```

The [Colab notebook](examples/colab_fnosets_darcy.ipynb) starts with the
smooth preset below. Rerun its settings and data preparation cells after
changing a parameter. The notebook uses separate cache folders for each
sampling configuration. Change `tag` for another draw with the same parameters.

```bash
python -m examples.data_gen.data_generation_darcy \
    --no-of-operators 100 --no-of-examples 40 --output-dir darcy_smooth \
    --coefficient-distribution smooth --a-variance 0.36 --a-width 0.15 \
    --f-variance 9 --f-length-scale 0.15
```

Smooth coefficients use `a = exp(g)` with a zero-mean Gaussian field `g`.
The CLI defaults to `discontinuous`, switching between two independent log
fields with offsets of ±3 (`--spread`) and switching width 0.025
(`--width-rough`). In both cases `--a-variance` and `--a-width` describe the
Gaussian fields before exponentiation (CLI defaults 0.5 and 0.2). For tensors,
these settings apply to both diagonal fields. The forcing variance and
correlation length default to 4 and 0.4. All variances are squared standard
deviations.

Train with either loss. Using the same seed, data, and sampling parameters
keeps the operator splits and evaluation examples identical across runs.

```bash
python -m examples.train_fnosets_darcy --data-dir darcy_data \
    --loss l2 --output-dir runs/darcy_l2

python -m examples.train_fnosets_darcy --data-dir darcy_data \
    --loss h1 --output-dir runs/darcy_h1
```

Use a fresh output directory for each run. The script selects CUDA when
available and otherwise uses CPU. Run `python -m examples.train_fnosets_darcy --help`
for all options.

| Option | Default | Meaning |
| --- | --- | --- |
| `--n-context` | 8 | Distinct observed pairs per query |
| `--samples-per-operator` | 5 | Context/query draws per operator per pass |
| `--batch-size` | 4 | Context sets and queries per training step |
| `--val-fraction`, `--test-fraction` | 0.1 each | Fractions of operators held out |
| `--seed` | 0 | Split, sampling, and model initialization seed |
| `--hidden-channels` | 32 | Width of the spatial latent fields |
| `--n-modes` | 12 12 | Fourier modes along each axis |
| `--encoder-layers`, `--decoder-layers` | 4 each | FNO blocks per branch |
| `--channel-mlp-expansion` | 2.0 | Hidden width multiplier for channel MLPs in every FNO branch |
| `--normalize` / `--no-normalize` | enabled | Standardize inputs and targets with training statistics |
| `--epochs`, `--lr` | 30, 0.001 | `neuralop.training.AdamW` training settings |
| `--scheduler`, `--min-lr` | constant, 0.000001 | Use `cosine` to decay from the initial rate to the minimum over the training epochs |
| `--weight-decay` | 0.0001 | AdamW weight decay |
| `--loss` | l2 | Relative L2 or H1 for optimization and checkpoint selection. Both are reported. |

For example, append `--scheduler cosine --min-lr 1e-6` to either training
command. Each epoch's learning rate is recorded in `metrics.json`.

## Evaluate context size and operator swaps

Run both diagnostics on an existing forward checkpoint with its original chunks.

```bash
python examples/evaluate_fnosets_context.py --run-dir runs/darcy_l2 \
    --data-dir darcy_data --context-sizes 1 2 4 8 16 24 32 --repeats 5
```

The evaluator reads the saved split from `run.json` and the weights from
`best.pt`. It uses each forcing as a query, samples a random order of the other
pairs for each draw, and uses nested prefixes of that order for the context
sizes. The maximum size is one less than the number of pairs per operator.
The mismatched condition uses intact pairs from a different training operator.
The query and target stay fixed across both conditions.

The printed table summarizes the per-query records in `context_eval.csv` in
the run folder. Use `--output` to save a different CSV. The matched and
mismatched columns are mean relative L2 errors. A positive `delta_l2` means
swapping operators hurt accuracy. `prediction_change` is the L2 distance
between predictions divided by the target L2 norm. The training split can
include queries used during optimization.

## Sampling and prediction

The dataset memory-maps `darcy_chunk_*.pt` files and groups observations by
global operator ID. At least three operators and `n_context + 1` pairs per
operator are needed. Each split gets at least one operator.

Every epoch shuffles the training samples. Each sample draws a query and
context indices without replacement from one operator's saved pairs. A query
can recur in other draws. Validation and test draws stay fixed. With 80
training operators and five draws each, one epoch contains 400 samples.

For batch size B and context size N, both context tensors have shape
`(B, N, 1, H, W)`. The query and target have shape `(B, 1, H, W)`.
Three independently parameterized FNO encoders process the context forcings,
context solutions, and query. A pointwise MLP mixes each pair before averaging
over N. An FNO decoder combines this spatial mean with the encoded query.

Both scripts compute one global mean and sample standard deviation for each
of `f` and `u` across all training pairs. Inverse training also computes these
statistics for each channel of `a`, counting each training operator once.
Validation and test use the same statistics. Training optimizes the chosen
loss on standardized targets. Pass raw fields to the saved model and it
returns predictions in physical units. Use `--no-normalize` to disable this.

Both losses average per-sample relative errors. H1 includes the field and its
first derivatives. It restores the known zero Dirichlet boundary and uses
nonperiodic finite differences with spacing `1/(H+1)` and `1/(W+1)`. H1
requires at least two interior nodes per axis.

## Results and checkpoints

- `run.json` records the configuration and global operator IDs in each split.
- `best.pt` stores weights and configuration, including normalization statistics, at the lowest physical validation error for `--loss`.
- `metrics.json` records the training objective (`train_objective`) and relative errors in physical units (`train_l2`, `train_h1`, `val_l2`, `val_h1`) each epoch. It includes `best_val_l2`, `best_val_h1`, `test_l2` and `test_h1` for the selected checkpoint. The original `train`, `val`, `best_val` and `test` fields track the selected physical metric.

Use the saved `model_config` to reconstruct the model. For compatibility with
older checkpoints, bare model constructors retain expansion 0.5, no
normalization and inverse softplus when those options are omitted.

```python
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from models import FNOSets
from utils.darcy_dataset import DarcyDataset, load_darcy_chunks

run = Path("runs/darcy_l2")
config = json.loads((run / "run.json").read_text())
args = config["args"]
test = DarcyDataset(load_darcy_chunks(args["data_dir"]), config["operator_ids"]["test"],
                    args["n_context"], args["samples_per_operator"], fixed_seed=args["seed"])
batch = next(iter(DataLoader(test, batch_size=args["batch_size"])))
checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
model = FNOSets(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
with torch.no_grad():
    prediction = model(batch["f_context"], batch["u_context"], batch["f_query"])
```

Run the tests with `python -m unittest discover -s tests`.

## Inverse Darcy experiments

`FNOSetsInverse` reconstructs the coefficient from a set of observed forcing
and solution pairs. It pools the encoded pairs and decodes the resulting
spatial field directly. There is no query, so `--n-context` can use all
available pairs. In that case, set `--samples-per-operator 1` to avoid
repeating the same set in different orders.

Use the existing scalar chunks for a scalar inverse run. These commands work
from the repository root. In a Colab cell, prefix each command with `!`.

```bash
python examples/train_fnosets_inverse_darcy.py --coefficient-type scalar \
    --data-dir darcy_data --loss l2 --output-dir runs/inverse_scalar
```

For symmetric tensor coefficients, generate a separate dataset and train on it.

```bash
python examples/data_gen/data_generation_darcy.py --coefficient-type tensor \
    --no-of-operators 100 --no-of-examples 40 --output-dir darcy_tensor_data

python examples/train_fnosets_inverse_darcy.py --coefficient-type tensor \
    --data-dir darcy_tensor_data --loss h1 --output-dir runs/inverse_tensor
```

Both entry points share the operator split, sampling, optimizer, and checkpoint
logic. The inverse script infers the coefficient grid from the chunks and
saves its shape and coefficient type in `best.pt`. The default 32 × 32
interior observations yield 65 × 65 coefficient predictions.

| Coefficient type | Stored `a` for C operators | Prediction for batch B |
| --- | --- | --- |
| Scalar | `(C, H, W)` | `(B, 1, H, W)` |
| Symmetric tensor | `(C, 3, H, W)` | `(B, 3, H, W)` |

The tensor channel order is **(a11, a22, a12)** with a21 = a12. The loader
also accepts symmetric `a` arrays of shape `(C, H, W, 2, 2)`. The generator
samples two independent scalar fields for the diagonal and sets
`a12 = 0.8 * tanh(g) * sqrt(a11 * a22)` with a smooth Gaussian field `g`.

Inverse training defaults to `--output-activation identity`, which leaves
predictions unconstrained. To enforce positive scalar predictions or positive
definite matrices, use `--output-activation softplus`. This applies softplus
to scalar or diagonal entries after undoing normalization and bounds the
tensor correlation while allowing either sign for the off-diagonal entry.

Both inverse losses compute one relative norm per operator. They weight
the squared off-diagonal component twice to match the full matrix Frobenius
norm. Inverse H1 uses finite differences on the coefficient grid, including
its observed boundary nodes, with no zero padding.

To run inference from a tensor checkpoint with one operator's first eight pairs:

```python
import torch
from models import FNOSetsInverse
from utils.darcy_dataset import load_darcy_chunks

checkpoint = torch.load("runs/inverse_tensor/best.pt", map_location="cpu", weights_only=True)
model = FNOSetsInverse(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
operators = load_darcy_chunks("darcy_tensor_data", coefficient_type="tensor")
a, f, u = operators[0]
with torch.no_grad():
    prediction = model(f[None, :8, None], u[None, :8, None])
    a11, a22, a12 = prediction[0]
```
