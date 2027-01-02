#!/bin/bash
#SBATCH --job-name=fno-generate_calderon
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/hprc/grace/common.sh"

data=${DATA_DIR:-$root/datasets/calderon/${DATA_TAG:-pilot}}
operators=${OPERATORS:-100}
chunk_size=${CHUNK_SIZE:-50}
seed=${DATA_SEED:-0}
batch_size=${GEN_BATCH_SIZE:-20}

generate calderon --storage "${STORAGE:-matrix}" --boundary-grid "${BOUNDARY_GRID:-64}" \
    --a-variance "${A_VARIANCE:-0.36}" --a-length-scale "${A_LENGTH_SCALE:-0.15}" \
    --no-of-examples "${EXAMPLES:-20}" --d-distribution "${PROBES:-gaussian}" \
    --d-variance "${D_VARIANCE:-1}" --d-length-scale "${D_LENGTH_SCALE:-0.15}" \
    --spectral-decay "${DECAY:-1}" --no-progress "$@"
