# Shared by jobs submitted from the repository root. Slurm spools a copy of
# the batch file, so paths must be relative to SLURM_SUBMIT_DIR.
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
root=${FNO_ROOT:-${SCRATCH:?Missing scratch directory}/fnosets}
venv=${FNO_VENV:-$root/environments/grace}
if [[ ! -s "$venv/modules.txt" || ! -x "$venv/bin/python" ]]; then
    echo "Run hprc/setup_environment.sh before submitting jobs. Missing environment in $venv" >&2
    exit 1
fi
IFS=: read -r -a modules < "$venv/modules.txt"
module purge
module load "${modules[@]}"
export PATH="$venv/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLCONFIGDIR="$root/cache/matplotlib" CUPY_CACHE_DIR="$root/cache/cupy"
mkdir -p "$root"/{datasets,runs,logs,cache} "$MPLCONFIGDIR" "$CUPY_CACHE_DIR"
echo "Job $SLURM_JOB_ID on $(hostname), repo $(git rev-parse --short HEAD), environment $venv"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

generate() {
    local problem=$1
    shift
    local index=${SLURM_ARRAY_TASK_ID:-0} count=${SLURM_ARRAY_TASK_COUNT:-1}
    if (( ${SLURM_ARRAY_TASK_MIN:-0} != 0 || ${SLURM_ARRAY_TASK_MAX:-0} != count - 1 )); then
        echo "Use a contiguous, zero-based array such as --array=0-3%2." >&2
        return 1
    fi
    local -a args=(--device cuda --output-dir "$data" --seed "$seed"
                   --no-of-operators "$operators" --chunk-size "$chunk_size"
                   --batch-size "$batch_size" --shard-index "$index" --num-shards "$count")
    if [[ ${GEN_RESUME:-0} == 1 ]]; then args+=(--resume); fi
    python -m "examples.data_gen.data_generation_$problem" "${args[@]}" "$@"
}

train() {
    local script=$1
    shift
    local -a args=(--data-dir "$data" --output-dir "$output" --device cuda
                   --epochs "$epochs" --batch-size "$batch_size" --n-context "$context"
                   --samples-per-operator "$samples" --hidden-channels "$channels"
                   --n-modes "$modes" "$modes" --encoder-layers "$encoder_layers"
                   --decoder-layers "$decoder_layers" --loss "$loss" --lr "$lr"
                   --scheduler "$scheduler" --min-lr "$min_lr" --seed "$seed"
                   --checkpoint-every "$checkpoint_every" --no-progress)
    if [[ ${TRAIN_RESUME:-0} == 1 ]]; then args+=(--resume); fi
    echo "Reading $data, writing $output"
    python -m "examples.$script" "${args[@]}" "$@"
}
