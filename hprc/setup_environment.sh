#!/bin/bash
# Run once on Grace after loading Python 3.11 and CUDA 12.x with their prerequisites.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${FNO_ROOT:-${SCRATCH:?Run on Grace or set FNO_ROOT}/fnosets}
venv=${FNO_VENV:-$root/environments/grace}
torch_version=${TORCH_VERSION:-2.9.1}
torch_index=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

: "${LOADEDMODULES:?Load the Python and CUDA modules before setup}"
python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10 through 3.12"'
mkdir -p "$root"/{environments,datasets,runs,logs,cache}
export PIP_CACHE_DIR="$root/cache/pip"
export PYTHONNOUSERSITE=1
if [[ -f "$venv/modules.txt" && $(<"$venv/modules.txt") != "$LOADEDMODULES" ]]; then
    echo "Module list differs from $venv/modules.txt. Load the original modules or set a new FNO_VENV." >&2
    exit 1
fi
python3 -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install --index-url "$torch_index" "torch==$torch_version"
"$py" -m pip install -r hprc/requirements.txt
"$py" -m pip check
"$py" -c 'import torch, cupy, neuralop, scipy; assert torch.version.cuda and torch.version.cuda.startswith("12."), "Expected a CUDA 12 PyTorch build"'
"$py" -m pip freeze > "$venv/packages.txt"
printf '%s\n' "$LOADEDMODULES" > "$venv/modules.txt"
echo "Environment ready in $venv. Run the GPU smoke test before generating data."
