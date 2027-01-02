#!/bin/bash
#SBATCH --job-name=fno-train_calderon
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

approach=${APPROACH:-lift}
data=${DATA_DIR:-$root/datasets/calderon/${DATA_TAG:-pilot}}
output=${RUN_DIR:-$root/runs/calderon/${RUN_TAG:-${DATA_TAG:-pilot}}/$approach-${PROBES:-default}}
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

# Stored pairs inherit the generator settings. Matrix storage also permits overrides.
if [[ -n ${PROBES:-} ]]; then set -- --d-distribution "$PROBES" "$@"; fi
if [[ -n ${DECAY:-} ]]; then set -- --spectral-decay "$DECAY" "$@"; fi
train train_fnosets_calderon --approach "$approach" "$@"
