#!/bin/bash
# Same conductivities, splits and sampling settings for every architecture.
set -euo pipefail
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Grace project account}"
export DATA_TAG=${DATA_TAG:-benchmark-2000} STORAGE=matrix
export OPERATORS=${OPERATORS:-2000} CHUNK_SIZE=${CHUNK_SIZE:-100}
export CHANNELS=${CHANNELS:-128} EPOCHS=${EPOCHS:-10}
if [[ -n ${RUN_DIR:-} ]]; then echo 'Use RUN_TAG to keep model outputs separate.' >&2; exit 1; fi
job=$(sbatch --parsable --array="${GEN_ARRAY:-0-3%2}" hprc/grace/generate_calderon.slurm)
echo "Calderón generation job $job"
for probes in gaussian sine; do
    for approach in lift 1d matrix; do
        PROBES=$probes APPROACH=$approach sbatch --dependency="afterok:${job%%;*}" \
            --kill-on-invalid-dep=yes --job-name="fno-$approach-$probes" \
            --time="${TRAIN_TIME:-02:00:00}" hprc/grace/train_calderon.slurm
    done
done
