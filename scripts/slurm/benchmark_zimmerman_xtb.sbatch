#!/usr/bin/env bash
#SBATCH --job-name=xtb_zbench
#SBATCH --partition=milan_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=runs/zimmerman_xtb_baseline/logs/%x.%A_%a.out
#SBATCH --error=runs/zimmerman_xtb_baseline/logs/%x.%A_%a.err

# GFN2-xTB baseline for the Zimmerman 2013 SE-GSM benchmark.
#
# Identical protocol to the ReactIP v1 run (same 74 in-domain reactions, same
# driving coordinates, same DLC/30-node/100-iter/500-guard settings, same
# scoring vs the published DFT references) with GFN2-xTB as the energy/force
# engine — the semiempirical method the original Dandelion/Halo8 discovery
# pipeline used. CPU-only; the MLIP is not loaded.
#
# Submit (full run, 8 shards):
#   sbatch --array=0-7 scripts/slurm/benchmark_zimmerman_xtb.sbatch
# Submit (smoke, one reaction):
#   BENCH_ONLY=Z075 sbatch --array=0-0 scripts/slurm/benchmark_zimmerman_xtb.sbatch

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
DATASET=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/gsm_reaction_dataset
RUN_ROOT="$REPO_ROOT/runs/${BENCH_OUT_SUBDIR:-zimmerman_xtb_baseline}"

SHARD_COUNT="${BENCH_SHARD_COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SUBSET="${BENCH_SUBSET:-domain}"
TIMEOUT="${BENCH_TIMEOUT:-900}"
COORD="${BENCH_COORD:-DLC}"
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
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR"

echo "=================================================================="
echo "GFN2-xTB Zimmerman baseline"
echo "  array task : ${SLURM_ARRAY_TASK_ID:-0} / shard_count=$SHARD_COUNT"
echo "  node       : $(hostname)"
echo "  subset     : $SUBSET   only=${BENCH_ONLY:-<none>}   timeout=${TIMEOUT}s"
echo "=================================================================="

ONLY_ARG=()
if [[ -n "${BENCH_ONLY:-}" ]]; then
  ONLY_ARG=(--only "$BENCH_ONLY")
fi

python scripts/benchmark_zimmerman.py \
  --engine xtb \
  --dataset "$DATASET" \
  --out "$RUN_ROOT" \
  --subset "$SUBSET" \
  "${ONLY_ARG[@]}" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --shard-count "$SHARD_COUNT" \
  --device cpu \
  --timeout "$TIMEOUT" \
  --num-nodes 30 \
  --max-iters 100 \
  --max-opt-steps 20 \
  --optimizer eigenvector_follow \
  --coord-type "$COORD" \
  --rtype 2 \
  --max-force "$MAXFORCE" \
  --max-abs-energy "$MAXE" \
  --dqmag-max "$DQMAG" \
  --no-export-artifacts

echo "Array task ${SLURM_ARRAY_TASK_ID:-0} finished with exit $?"
