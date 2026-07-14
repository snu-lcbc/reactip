#!/usr/bin/env bash
#SBATCH --job-name=rip_zbench
#SBATCH --partition=g3090_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=runs/zimmerman_benchmark/logs/%x.%A_%a.out
#SBATCH --error=runs/zimmerman_benchmark/logs/%x.%A_%a.err

# ReactIP SE-GSM benchmark on the Zimmerman 2013 reaction set.
# One Slurm array task == one shard of reactions; the model is loaded once per
# task and reused across the shard's reactions. Each reaction is scored against
# the published DFT reference (TS found? verified saddle? TS-RMSD? product match?).
#
# Reusable knobs (env vars, all optional):
#   BENCH_SHARD_COUNT  number of shards (default = array size; set to match --array)
#   BENCH_SUBSET       domain | organic | all   (default: domain -> 74 reactions)
#   BENCH_ONLY         comma-separated reaction ids/prefixes (overrides subset; for smoke)
#   BENCH_TIMEOUT      per-reaction wall-clock timeout in s (default: 900)
#
# Submit (full run, 10 shards):
#   sbatch --array=0-9 scripts/slurm/benchmark_zimmerman.sbatch
# Submit (smoke, one reaction):
#   BENCH_ONLY=Z075 sbatch --array=0-0 scripts/slurm/benchmark_zimmerman.sbatch

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
DATASET=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/gsm_reaction_dataset
RUN_ROOT="$REPO_ROOT/runs/${BENCH_OUT_SUBDIR:-zimmerman_benchmark}"
# sm86-compiled model for the RTX 3090 (g3090) nodes; portable package as fallback.
MODEL="$REPO_ROOT/models/model_e1f9_l2_f32_cuda_sm86.nequip.pt2"
FALLBACK_MODEL="$REPO_ROOT/models/model_e1f9_l2_f32.nequip.zip"

SHARD_COUNT="${BENCH_SHARD_COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SUBSET="${BENCH_SUBSET:-domain}"
TIMEOUT="${BENCH_TIMEOUT:-900}"
# DLC matches the project's production MLIP reaction searches (combustion sbatch);
# TRIC destabilizes eigenvector-following node optimization for fragment-approach
# driving coordinates (string diverges into atomic collisions).
COORD="${BENCH_COORD:-DLC}"
# Tunable guards / growth (defaults = v1 config). v2 re-run overrides via env:
#   BENCH_DQMAG=0.5 BENCH_MAXFORCE=1000 BENCH_MAXE=30000 BENCH_TIMEOUT=1800
DQMAG="${BENCH_DQMAG:-0.8}"
MAXFORCE="${BENCH_MAXFORCE:-500}"
MAXE="${BENCH_MAXE:-10000}"

cd "$REPO_ROOT"
mkdir -p "$RUN_ROOT/logs"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export REACTIP_PYGSM_DIR="$PYGSM_DIR"
export PYTHONPATH="$PYGSM_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$RUN_ROOT/_mplconfig"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR"

echo "=================================================================="
echo "ReactIP Zimmerman benchmark"
echo "  array task : ${SLURM_ARRAY_TASK_ID:-0} / shard_count=$SHARD_COUNT"
echo "  node/gpu   : $(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  subset     : $SUBSET   only=${BENCH_ONLY:-<none>}   timeout=${TIMEOUT}s"
echo "  model      : $MODEL"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

ONLY_ARG=()
if [[ -n "${BENCH_ONLY:-}" ]]; then
  ONLY_ARG=(--only "$BENCH_ONLY")
fi

python scripts/benchmark_zimmerman.py \
  --model "$MODEL" \
  --fallback-model "$FALLBACK_MODEL" \
  --dataset "$DATASET" \
  --out "$RUN_ROOT" \
  --subset "$SUBSET" \
  "${ONLY_ARG[@]}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --shard-count "$SHARD_COUNT" \
  --device cuda \
  --timeout "$TIMEOUT" \
  --num-nodes 30 \
  --max-iters 100 \
  --max-opt-steps 20 \
  --optimizer eigenvector_follow \
  --coord-type "$COORD" \
  --rtype 2 \
  --max-force "$MAXFORCE" \
  --max-abs-energy "$MAXE" \
  --dqmag-max "$DQMAG"

echo "Array task ${SLURM_ARRAY_TASK_ID:-0} finished with exit $?"
