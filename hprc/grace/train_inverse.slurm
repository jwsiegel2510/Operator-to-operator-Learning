#!/bin/bash
#SBATCH --job-name=fno-train_inverse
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
output=${RUN_DIR:-$root/runs/inverse/${RUN_TAG:-${DATA_TAG:-pilot}}}
epochs=${EPOCHS:-5}
batch_size=${BATCH_SIZE:-8}
context=${CONTEXT:-8}
samples=${SAMPLES:-5}
channels=${CHANNELS:-64}
modes=${MODES:-16}
encoder_layers=${ENCODER_LAYERS:-4}
decoder_layers=${DECODER_LAYERS:-4}
loss=${LOSS:-h1}
lr=${LR:-0.001}
scheduler=${SCHEDULER:-cosine}
min_lr=${MIN_LR:-0.000001}
seed=${TRAIN_SEED:-0}
checkpoint_every=${CHECKPOINT_EVERY:-0}

train train_fnosets_inverse_darcy --coefficient-type "${COEFFICIENT_TYPE:-scalar}" "$@"
