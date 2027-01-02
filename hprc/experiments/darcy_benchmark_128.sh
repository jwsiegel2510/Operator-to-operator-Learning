#!/bin/bash
# Run from the repository root. Reuse the Darcy array and both training jobs.
set -euo pipefail
export DATA_TAG=${DATA_TAG:-benchmark-1000-128}
export OPERATORS=${OPERATORS:-1000} CHUNK_SIZE=${CHUNK_SIZE:-50}
export A_GRID=${A_GRID:-128} F_GRID=${F_GRID:-128}
export GEN_TIME=${GEN_TIME:-02:00:00} EPOCHS=${EPOCHS:-3}
exec bash hprc/experiments/darcy_benchmark.sh
