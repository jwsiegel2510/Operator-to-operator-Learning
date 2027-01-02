#!/bin/bash
# From the repository root. Both training jobs wait for the entire array.
set -euo pipefail
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Grace project account}"
export DATA_TAG=${DATA_TAG:-benchmark-2000}
export OPERATORS=${OPERATORS:-2000} CHUNK_SIZE=${CHUNK_SIZE:-100}
export CHANNELS=${CHANNELS:-128} EPOCHS=${EPOCHS:-10}
if [[ -n ${RUN_DIR:-} ]]; then echo 'Use RUN_TAG to keep model outputs separate.' >&2; exit 1; fi
job=$(sbatch --parsable --array="${GEN_ARRAY:-0-3%2}" \
    ${GEN_TIME:+--time="$GEN_TIME"} hprc/grace/generate_darcy.slurm)
echo "Darcy generation job $job"
for task in forward inverse; do
    sbatch --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
        --time="${TRAIN_TIME:-02:00:00}" "hprc/grace/train_$task.slurm"
done
