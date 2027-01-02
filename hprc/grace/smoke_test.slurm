#!/bin/bash
#SBATCH --job-name=fno-smoke_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/hprc/grace/common.sh"

# Check both GPU libraries and exercise the same PDE and FNO operations as the pilots.
python - <<'PY'
import cupy
import neuralop
import numpy as np
import torch
from examples.data_gen.darcy_solver_2d import _uniform_grid_solver_scalar_batch
from examples.data_gen.dirichlet_neumann import single_side_dirichlet_neumann_matrix
from models import FNOSets, FNOSetsCalderon, FNOSetsInverse

print("Torch", torch.__version__, "CuPy", cupy.__version__, "neuralop", neuralop.__version__)
if not torch.cuda.is_available() or not cupy.cuda.runtime.getDeviceCount():
    raise RuntimeError("Both PyTorch and CuPy need a visible CUDA GPU")
a = np.ones((10, 10))
f = np.random.default_rng(0).normal(size=(2, 8, 8))
for solve, args in [(_uniform_grid_solver_scalar_batch, (a, f)),
                    (single_side_dirichlet_neumann_matrix, (8, 8, a))]:
    cpu = solve(*args, device="cpu")
    gpu = solve(*args, device="cuda")
    np.testing.assert_allclose(gpu.get(), cpu, rtol=1e-5, atol=1e-7)
    print(solve.__name__, "CPU and GPU agree")

settings = dict(n_modes=(4, 4), hidden_channels=8, encoder_layers=1, decoder_layers=1)
pairs = torch.randn(2, 2, 1, 8, 8, device="cuda")
traces = pairs[..., 0]
models = [(FNOSets(**settings), (pairs, pairs, pairs[:, 0])),
          (FNOSetsInverse(**settings), (pairs, pairs))]
models.extend((FNOSetsCalderon(k, **settings), (traces, traces)) for k in FNOSetsCalderon.approaches)
for model, inputs in models:
    output = model.cuda()(*inputs)
    output.square().mean().backward()
    if not torch.isfinite(output).all() or not all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Missing gradient or nonfinite model result")
    print(type(model).__name__, getattr(model, "approach", ""), "forward and backward passed")
PY
