# Operator-to-operator Learning

FNOSets predicts the solution of a 2D Darcy problem given a query forcing and
a set of forcing–solution pairs from the same unknown operator. The coefficient
`a` identifies the operator in the data and is never an input to the model.

For single-side conductivity reconstruction, see [Run a Calderón experiment](#run-a-calderón-experiment).
For trained models, see [Visualize test predictions](#visualize-test-predictions).
For Texas A&M Grace, see the [HPRC setup and Slurm jobs](hprc/README.md).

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
sampling configuration. Change `data_seed` for another draw with the same parameters.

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
| `--progress` / `--no-progress` | enabled | Show progress bars during normalization, training, validation and testing |
| `--checkpoint-every` | 0 | Additional saves every N training batches. Zero saves only after validation each epoch. |
| `--resume` | disabled | Continue from `last.pt` in the specified output directory |
| `--cache-normalization` / `--no-cache-normalization` | enabled | Cache training statistics across runs |
| `--cache-dir` | `DATA_DIR/.fnosets-cache` | Store the small normalization files here |

For example, append `--scheduler cosine --min-lr 1e-6` to either training
command. Each epoch's learning rate is recorded in `metrics.json`.

## Reproduce, resume or parallelize data generation

Both generators accept these options. The same commands work from a terminal
or in Colab with a leading `!`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--seed` | 0 | Dataset seed, independent of the training split and context seed |
| `--device` | `auto` | Choose CuPy when available, otherwise CPU. Use `cpu`, `cuda` or `cuda:0` to require a backend or visible GPU. |
| `--resume` | Off | Check and reuse completed files and compute missing chunks |
| `--num-shards` | 1 | Number of independent workers sharing one output directory |
| `--shard-index` | 0 | Zero-based index of this worker |

For a two-worker run, launch the following command on each worker, changing
`--shard-index` from 0 to 1 on the second. On Grace, the [Slurm array](hprc/README.md)
sets both worker options automatically. Each process uses one device.

```bash
python -m examples.data_gen.data_generation_darcy \
    --coefficient-distribution smooth --no-of-operators 100 --no-of-examples 20 \
    --chunk-size 10 --batch-size 20 --seed 7 --device cuda \
    --num-shards 2 --shard-index 0 --output-dir darcy_seed7
```

The operator count is **global**. Worker 0 gets chunks 0, 2, 4, … and
worker 1 gets 1, 3, 5, …. Use at most one worker per chunk. Use a common
filesystem with working file locks and atomic renames. Each worker returns
the paths assigned to it, including validated files on resume.

The same seed and global operator ID reproduce the random inputs regardless
of scheduling, chunk size or solver batch size. Darcy coefficients and
forcings use independent random streams. Numerical solves can differ slightly
between hardware and library versions. Keep the original chunks for exact
training restarts.

To recover from interruption, rerun with `--resume`. You can change the worker
count, device or batch size. Keep the total, chunk size, seed, grid and
distribution settings fixed. A generation JSON file records these settings.
The generator checks existing file checksums, metadata, ranges, shapes, dtypes
and finite values. It stops on a damaged file so you can inspect it and move
it aside before retrying. Only complete chunks are published. An interrupted
chunk is recomputed from its first operator.

Training checks for missing or inconsistent chunks of new datasets. Earlier
datasets remain readable, but generation cannot resume them without a matching
manifest. Keep the generation JSON file alongside the chunks when copying them.

## Monitor and resume training

Both training scripts display running relative L2 and H1 errors in physical
units, weighted by the number of predictions. The training ETA includes
validation. The first epoch estimates validation time from training throughput.
Later epochs use the previous validation duration. Times use hours, minutes
and seconds. Use `--no-progress` for compact batch logs.

For a long Colab run, you can add `--checkpoint-every 2500` to save after
every 2,500 training batches within each epoch. Each save replaces `last.pt`
after writing a temporary file. Allow enough disk space for both copies.
The optimizer makes these checkpoints substantially larger than `best.pt`.

```bash
python examples/train_fnosets_darcy.py --data-dir darcy_data \
    --output-dir runs/forward --epochs 10 --scheduler cosine --checkpoint-every 2500
```

After an interruption, repeat the original command with `--resume` added.

```bash
python examples/train_fnosets_darcy.py --data-dir darcy_data \
    --output-dir runs/forward --epochs 10 --scheduler cosine --checkpoint-every 2500 --resume
```

Keep the run folder intact. The script continues at the next batch after the
last save. Work since that save is repeated. Validation restarts if interrupted.
If the first checkpoint hasn't been written, start in a fresh directory.
Older runs with only `best.pt` still support evaluation but lack optimizer state.

Use the original training settings, including the **total** epoch count for
cosine scheduling. With constant learning rate, you can increase `--epochs`.
You can change the device, progress display, checkpoint interval and paths.
The trainer checks chunk identities and operator splits before resuming.
For Colab, keep `--output-dir` on Drive and use a local copy of the chunks if
available. In the notebook enter the original output folder under
`resume_forward` or `resume_inverse` and rerun the corresponding training cell
after setup.

Normalization caches are keyed by the chunk file names, archive metadata
(including tensor checksums) and training operator IDs. Forward and inverse
runs can reuse the same `f` and `u` statistics. Inverse training computes
`a` statistics separately. Use `--cache-dir` on persistent storage to share
the cache across Colab runtimes. A resumed run uses its saved statistics
directly.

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
- `last.pt` stores the latest training weights, optimizer and scheduler states, configuration, split, history and PyTorch random states. Mid-epoch checkpoints also store the shuffle order, batch position, elapsed time and running totals.
- Each completed epoch updates `metrics.json`. The history includes `epoch_seconds` for training plus validation, excluding time offline and end-of-epoch file writes, and `val_seconds` for validation alone.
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

## Visualize test predictions

Open [visualize_fnosets.ipynb](examples/visualize_fnosets.ipynb) in Colab.
Set `run_dir` to the folder containing `run.json` and `best.pt`. If the original
data path was temporary, set `data_dir` to a copy of the same chunk files.
The notebook uses the saved normalization, test operator order and sampling
seed for forward Darcy, inverse Darcy and all three Calderón approaches.
Keep `metrics.json` alongside the checkpoint for history and depth curves.

Run through **Inspect test examples** to compare ground truth, prediction
and absolute error. Choose a global test operator ID and zero-based draw,
or leave the ID at `-1` for random examples. Set `save_dir` to export figures
to Drive. You can also call the helpers directly from the repository root.

```python
from utils.evaluation import EvaluationRun
from utils.plotting import plot_prediction

run = EvaluationRun("runs/darcy_l2", data_dir="darcy_data")
index = run.index(run.test.operator_ids[0], draw=0)
result = run.predict(index)
print(result.l2, result.h1)
fig = plot_prediction(result, show_inputs=True)
fig.savefig("prediction.png", dpi=180, bbox_inches="tight")
```

The optional scan shows error histograms, a mean absolute error map and
examples ranked by L2 or H1. Choose `full` to reproduce the logged test
averages or `subset` for one draw per sampled operator. The optional mean-field
baseline reads the training split. Context sweeps keep the same test query
and use nested observations. Checkpoint comparisons reuse the first run's
inputs and require matching dataset identities and a shared test operator.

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

## Run a Calderón experiment

`FNOSetsCalderon` predicts one smooth scalar conductivity field from a set
of bottom-edge Dirichlet values and matching outward conormal fluxes. The
interior source and Dirichlet values on the other three sides are zero.
Run these commands from the repository root with the same dependencies as Darcy.

### Generate observations

Choose one storage format per directory. For experiments with different
context sizes or probe distributions, store the complete discrete single-side
Dirichlet-to-Neumann (DtN) matrix for each conductivity.

```bash
python examples/data_gen/data_generation_calderon.py \
    --storage matrix --output-dir calderon_maps \
    --no-of-operators 100 --chunk-size 10 --boundary-grid 64 \
    --a-variance 0.36 --a-length-scale 0.15 --seed 0 \
    --d-distribution sine --spectral-decay 1.0
```

Alternatively, solve for and store a fixed set of pairs per operator.

```bash
python examples/data_gen/data_generation_calderon.py \
    --storage pairs --output-dir calderon_pairs \
    --no-of-operators 100 --chunk-size 10 --boundary-grid 64 \
    --a-variance 0.36 --a-length-scale 0.15 --seed 0 \
    --no-of-examples 20 --batch-size 10 \
    --d-distribution gaussian --d-variance 1.0 --d-length-scale 0.15
```

- `--boundary-grid M` selects the M interior nodes on the bottom edge at
  x = j/(M+1), with j from 1 to M. The conductivity has M+2 nodes on each
  axis including both endpoints. The default M is 64.
- The generator samples `a = exp(g)` with a smooth zero-mean Gaussian field
  on the physical grid. Variance and length scale describe **g**. Hold the
  seed, grid and coefficient settings fixed to generate identical conductivities
  across chunk sizes, storage choices and probe distributions.
- Sine probes use independent standard normal coefficients scaled by
  k^(-s) on sin(kπx), with s set by `--spectral-decay`. Set
  `--sine-modes K` to use the first K modes (default M).
  Gaussian probes use a squared-exponential covariance on the interior
  nodes. The solver's sine representation sets both corners to zero.
- `--device cpu` forces CPU generation. With a compatible CuPy installation
  the solver can use CUDA automatically. `--device cuda` requires it.
  `--batch-size` limits simultaneous solves for pairs. The matrix routine
  manages its own column batches.

Each float32 chunk has a global operator range, generation metadata and
the following tensors for C conductivities.

| Storage | Conductivity | Observations |
| --- | --- | --- |
| `pairs` | `a (C, M+2, M+2)` | `d` and `n` each `(C, no_of_examples, M)` |
| `matrix` | `a (C, M+2, M+2)` | `dtn (C, M, M)` acting on column vectors |

### Compare the three approaches

**All three architectures work with either storage format.** The training
script detects the storage format from the chunks. Each model sees only
the requested K context pairs. The full DtN matrix stays in the dataset
loader, even for the `matrix` approach.

```bash
for approach in lift 1d matrix; do
    python examples/train_fnosets_calderon.py \
        --data-dir calderon_maps --output-dir "runs/calderon_${approach}" \
        --approach "$approach" --n-context 8 --samples-per-operator 5 \
        --batch-size 4 --hidden-channels 32 --n-modes 12 12 \
        --epochs 10 --scheduler cosine --loss h1 --seed 0
done
```

| `--approach` | How the model constructs the input to the 2D FNO decoder |
| --- | --- |
| `lift` (default) | Extend each trace v as (1−y)v(x). Encode d and n separately with 2D FNOs, mix each pair and average over K. |
| `1d` | Encode both traces with 1D FNOs using the first mode count. Mix each pair and average. Extend the endpoint features by replication and apply a learned pointwise MLP to the pooled features and (x,y). |
| `matrix` | Form two channels from the empirical means of n dᵀ and d dᵀ over K. Pad the endpoint rows and columns with zeros. This approach has no context encoder. |

Stored pairs are sampled without replacement within a context. With matrix
storage the loader samples fresh d and computes n = DtN d. The generation
probe settings are defaults that can be overridden at training time for
matrix storage. For example, add `--d-distribution gaussian --d-length-scale 0.2`.
Changing the probe distribution for stored pairs requires new pairs.

Runs with matching data, probe settings, context size, sampling parameters
and seed share splits and context draws across approaches. Validation and
test contexts stay fixed. By default, d and n are each divided by a global
RMS to preserve the linear relation. Stored pairs use the training observations.
For matrix storage, the loader computes the exact second moments of the probe
distribution and its responses on training operators. The target uses the
training mean and standard deviation of a. The [monitoring and recovery options](#monitor-and-resume-training)
also apply here. Use `--output-activation softplus` for strictly positive
predictions or leave the default `identity` for unconstrained predictions.

The model takes `d_context` and `n_context` each shaped `(B, K, 1, M)` and
returns `(B, 1, M+2, M+2)` in physical units. The following example evaluates
a saved checkpoint on one of its original test contexts.

```python
import json
from pathlib import Path
import torch
from models import FNOSetsCalderon
from utils.calderon_dataset import CalderonDataset, dirichlet_factor, load_calderon_chunks

run = Path("runs/calderon_1d")
config = json.loads((run / "run.json").read_text())
args = config["args"]
operators, metadata = load_calderon_chunks(args["data_dir"])
factor = dirichlet_factor(metadata["boundary_grid"], **config["data_metadata"]["training_probes"])
test = CalderonDataset(operators, config["operator_ids"]["test"], args["n_context"],
                       args["samples_per_operator"], factor=factor, fixed_seed=args["seed"])
checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
model = FNOSetsCalderon(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
sample = test[0]
with torch.no_grad():
    prediction = model(sample["d_context"][None], sample["n_context"][None])
```

In addition to the coefficient L2 and H1 metrics, `metrics.json` records
`test_l2_by_depth` from the observed edge (y=0) to the opposite edge (y=1).
Each entry is the square root of the summed squared error divided by summed
target energy over test samples and x at that depth. It also records trainable
parameter count, end-to-end test seconds per prediction including data loading
and metrics, and peak allocated GPU bytes for CUDA runs.
