# FNOSets on Texas A&M Grace

Run these steps in a Bash shell on **Grace** from the repository root. The
jobs call the same Python entry points used in Colab. The Grace defaults
request one A100, four CPU cores and 24 GB of host memory. The smoke test
requests 15 minutes. Each pilot job requests one hour. These are starting
limits, not measured runtimes.

## 1. Prepare the environment once

After pushing the branch, clone it on Grace or update an existing checkout.

```bash
git clone --branch aditya-testing https://github.com/jwsiegel2510/Operator-to-operator-Learning.git
cd Operator-to-operator-Learning
myproject
module purge
module spider Python
module spider CUDA
```

Choose a compatible Python 3.11 and CUDA 12.x combination using the versions
and compiler prerequisites listed by `module spider` on Grace. Load those
modules in the login shell before running setup. Prefer CUDA 12.6 with the
default PyTorch wheel. Avoid stacking a PyTorch module on top of the venv.
See [Grace's Python environment instructions](https://hprc.tamu.edu/kb/User-Guides/Grace/)
and [HPRC's Python guide](https://hprc.tamu.edu/kb/Software/Python/).

```bash
module list
bash hprc/setup_environment.sh
```

The setup script builds a virtual environment under
`$SCRATCH/fnosets/environments/grace`, installs PyTorch and the dependencies in
[hprc/requirements.txt](requirements.txt), and records the loaded modules and
resolved packages in `modules.txt` and `packages.txt`. Compute jobs reload those
modules and use the same environment. Install packages during setup, outside
the compute jobs. The script checks imports without requiring a login-node GPU.

If you need a different CUDA 12 build, choose a matching `TORCH_VERSION` and
`TORCH_INDEX` from the [PyTorch wheel list](https://pytorch.org/get-started/previous-versions/).
Use a new `FNO_VENV` for a different software stack. Export the same `FNO_VENV`
for setup and submission. `FNO_ROOT` can likewise override `$SCRATCH/fnosets`.
Use absolute paths.

## 2. Configure submissions and check the GPU

In **each new shell**, set the account from the Grace line of `myproject`.
Slurm reads `SBATCH_ACCOUNT` at submission. Keep project IDs out of Git.
The output directory must exist before the first job starts.

```bash
export SBATCH_ACCOUNT=YOUR_GRACE_PROJECT_ACCOUNT
export SBATCH_OUTPUT="${FNO_ROOT:-$SCRATCH/fnosets}/logs/%x-%j.out"
sbatch hprc/grace/smoke_test.slurm
squeue -u "$USER"
```

Wait for the smoke test to succeed and inspect the log. It checks PyTorch
and CuPy, compares CPU and GPU solutions for Darcy and Calderón, and runs
forward and backward passes for all five models. CUDA failures stop the job.
Keep the checkout fixed while jobs are queued or running because they read
Python and shared shell files at execution time.

For any job, replace `JOB_ID` with the number printed by `sbatch`.

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
seff JOB_ID
```

See [Grace Slurm options](https://hprc.tamu.edu/kb/User-Guides/Grace/Batch/)
and [HPRC accounting](https://hprc.tamu.edu/kb/User-Guides/AMS/) for resource
limits and charges. Check both estimated cost and available SUs before
submitting several jobs.

## 3. Run the pilots

Generate one dataset at a time or submit both. Each command submits one
GPU job. Use the per-job files under [grace/](grace/) to change the defaults
or supply environment variables as shown below.

```bash
sbatch hprc/grace/generate_darcy.slurm
sbatch hprc/grace/generate_calderon.slurm
```

After the corresponding generator succeeds, submit the desired training jobs.
Each line below requests a separate GPU.

```bash
sbatch hprc/grace/train_forward.slurm
sbatch hprc/grace/train_inverse.slurm
APPROACH=lift sbatch hprc/grace/train_calderon.slurm
APPROACH=1d sbatch hprc/grace/train_calderon.slurm
APPROACH=matrix sbatch hprc/grace/train_calderon.slurm
```

| Pilot | Settings |
| --- | --- |
| Both datasets | 100 operators, 50 per chunk, data seed 0, log-coefficient variance 0.36 and length scale 0.15 |
| Darcy | Smooth scalar, 65 × 65 coefficients, 20 pairs at 64 × 64, forcing variance 9 and length scale 0.15 |
| Calderón | 64 boundary nodes, full DtN matrix storage, Gaussian probes by default |
| Training | 5 epochs, H1 loss, cosine schedule, 64 channels, 16 × 16 modes, 4 encoder and 4 decoder layers, 8 context pairs, 5 draws per operator and batch size 8 |

The Calderón `matrix` model has no learned encoders. All three approaches
can use the same matrix dataset. With `STORAGE=pairs`, keep the stored probe
settings at training time. Only the matrix storage format supports changing
the probes at training time.

The default data directories are `datasets/darcy/pilot` and
`datasets/calderon/pilot` under `$SCRATCH/fnosets`. Each model writes a
separate directory under `runs/`. The Calderón path includes the approach
and probe override (`default` means the generator settings). Preserve the
dataset and `run.json`, `metrics.json`, `best.pt` and `last.pt`. Copy important
results to persistent storage. [Scratch is shared with FASTER and is not backed up](https://hprc.tamu.edu/kb/User-Guides/Grace/Filesystems_and_Files/).

## 4. Scale generation and recover interrupted jobs

Use a contiguous zero-based Slurm array. Each worker receives the same total
operator count and seed. For example, the following creates 20 chunks across
four workers with at most two concurrent GPUs. The dependent training job
starts only after **all** array tasks succeed.

```bash
export DATA_TAG=darcy-2k-seed7 OPERATORS=2000 CHUNK_SIZE=100 DATA_SEED=7
job=$(sbatch --parsable --array=0-3%2 hprc/grace/generate_darcy.slurm)
CHANNELS=128 EPOCHS=10 sbatch --time=02:00:00 --dependency="afterok:${job%%;*}" \
    --kill-on-invalid-dep=yes hprc/grace/train_forward.slurm
```

If generation stopped early, keep the same exports and add `GEN_RESUME=1`.
Wait for the original workers to exit first. Resubmit the full array or use a
different worker count, including a single job. Finished files are checked
and skipped. A new array gets a new job ID, so resubmit any cancelled dependent
jobs against the new ID or wait until generation succeeds.

```bash
GEN_RESUME=1 sbatch --array=0-3%2 hprc/grace/generate_darcy.slurm
```

If **training** stopped, keep the original dataset, run directory, seed,
model and schedule. Use `TRAIN_RESUME=1` with the same training settings.
For the example above, after generation is complete and `last.pt` exists, run

```bash
TRAIN_RESUME=1 CHANNELS=128 EPOCHS=10 sbatch --time=02:00:00 hprc/grace/train_forward.slurm
```

A cosine run needs its original total epoch count. `CHECKPOINT_EVERY=250`
adds saves every 250 training batches to the usual epoch checkpoints. If the
first job stopped before any checkpoint, choose a fresh `RUN_TAG`. See
[dataset recovery](../README.md#reproduce-resume-or-parallelize-data-generation)
and [training recovery](../README.md#monitor-and-resume-training).

## 5. Submit the benchmark comparisons

Start in a fresh shell with the account and log settings from step 2 to
avoid carrying over pilot overrides. These scripts **submit multiple jobs**.
Choose one after measuring the pilot runtimes.

### Darcy at 128 × 128

From the repository root on Grace, submit the generation array and both
training jobs with one command.

```bash
bash hprc/experiments/darcy_benchmark_128.sh
squeue -u "$USER"
```

This generates 1,000 smooth scalar operators with 20 pairs each and sets
both `A_GRID` and `F_GRID` to 128. Four array tasks generate five chunks of
50 operators each, with at most two tasks running together. The dataset
takes about 2.5 GiB under `$SCRATCH/fnosets/datasets/darcy/benchmark-1000-128`.

Once all four tasks succeed, the forward and inverse jobs can run concurrently.
Each trains for three epochs with 128 channels, eight context pairs, batch
size eight, and the pilot H1 and cosine settings. Each generation task and
each training job has a two-hour limit. Use `GEN_TIME` and `TRAIN_TIME` to
adjust them independently.

Results go under `$SCRATCH/fnosets/runs/{forward,inverse}/benchmark-1000-128`.
The final training log reports peak PyTorch GPU allocation in GiB and
`metrics.json` records it as `peak_gpu_bytes`.

If a training job runs out of GPU memory, retry just that model with a
smaller batch and a fresh run tag. For example, to retry the forward model
on the completed dataset, run

```bash
DATA_TAG=benchmark-1000-128 RUN_TAG=benchmark-1000-128-b4 \
    BATCH_SIZE=4 CHANNELS=128 EPOCHS=3 sbatch --time=02:00:00 hprc/grace/train_forward.slurm
```

### Original 2,000-operator benchmarks

```bash
bash hprc/experiments/darcy_benchmark.sh
bash hprc/experiments/calderon_benchmark.sh
```

Each submits four generation tasks (at most two active together), then
queues training with a two-hour limit per model. Darcy submits two training
jobs. Calderón submits six, covering all combinations of `lift`, `1d` and
`matrix` with Gaussian and sine probes on the same conductivities. Each uses
2,000 operators, 128 channels, 10 epochs and the remaining pilot settings.
Training jobs can run concurrently. `GEN_ARRAY` controls only generation.
`TRAIN_TIME` changes the training limit. For larger runs, set `GEN_TIME`
for Darcy or adjust the generation wall time in the Calderón Slurm file.

### Configuration overrides

| Overrides | Purpose |
| --- | --- |
| `DATA_TAG`, `RUN_TAG` | Choose dataset and run names. Run tag defaults to data tag. Set a new run tag for each training configuration. |
| `DATA_DIR`, `RUN_DIR` | Override an individual job's full paths. Use separate output directories for concurrent jobs. |
| `OPERATORS`, `CHUNK_SIZE`, `EXAMPLES`, `DATA_SEED`, `GEN_BATCH_SIZE` | Generation size, random draw and solve batching |
| `A_GRID`, `F_GRID`, `COEFFICIENT_TYPE`, `DISTRIBUTION` | Darcy coefficient and forcing settings. Set the same coefficient type for inverse training. |
| `STORAGE`, `BOUNDARY_GRID`, `PROBES`, `DECAY`, `APPROACH` | Calderón observation format, probe distribution, spectral decay and model |
| `CONTEXT`, `SAMPLES`, `BATCH_SIZE`, `CHANNELS`, `MODES`, `ENCODER_LAYERS`, `DECODER_LAYERS` | Context size, draws per operator and model dimensions |
| `EPOCHS`, `LOSS`, `LR`, `SCHEDULER`, `MIN_LR`, `TRAIN_SEED` | Training schedule, objective and sampling seed |

Extra options after a Slurm filename go to its Python script. For example,
`RUN_TAG=positive sbatch hprc/grace/train_inverse.slurm --output-activation softplus`.
Use Slurm options such as `--time` **before** the filename.
