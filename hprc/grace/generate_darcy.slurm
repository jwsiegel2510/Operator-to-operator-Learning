#!/bin/bash
#SBATCH --job-name=fno-generate_darcy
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

data=${DATA_DIR:-$root/datasets/darcy/${DATA_TAG:-pilot}}
operators=${OPERATORS:-100}
chunk_size=${CHUNK_SIZE:-50}
seed=${DATA_SEED:-0}
examples=${EXAMPLES:-20}
batch_size=${GEN_BATCH_SIZE:-20}

generate darcy --no-of-examples "$examples" \
    --coefficient-type "${COEFFICIENT_TYPE:-scalar}" --coefficient-distribution "${DISTRIBUTION:-smooth}" \
    --a-grid "${A_GRID:-65}" --f-grid "${F_GRID:-64}" \
    --a-variance "${A_VARIANCE:-0.36}" --a-width "${A_WIDTH:-0.15}" \
    --f-variance "${F_VARIANCE:-9.0}" --f-length-scale "${F_LENGTH_SCALE:-0.15}" "$@"
