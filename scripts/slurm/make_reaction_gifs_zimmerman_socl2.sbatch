#!/usr/bin/env bash
#SBATCH --job-name=rip_rxngif_zs
#SBATCH --partition=skylake_veryshort,milan_veryshort,rome_veryshort
#SBATCH --qos=veryshort
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=runs/reaction_gifs_logs/%x_%A_%a.out
#SBATCH --error=runs/reaction_gifs_logs/%x_%A_%a.err

# Render the combined three-panel reaction.gif for every SE-GSM run in the
# Zimmerman benchmark trees (array task 0) and the SOCl2 study trees (task 1),
# one group per exclusive CPU node. Pure matplotlib/imageio/rdkit rendering from
# raw outputs on disk -- no SE-GSM/MLIP recomputation, no GPU. The renderer
# streams frames to the GIF writer (O(1) frames/worker) so -j = all node cores is
# memory-safe. --exclusive because Slurm memory accounting is off (RealMemory=1),
# so grabbing the whole node is the only reliable way to secure its RAM.
#
# NOTE: the Zimmerman cases are single-run benchmark reactions (no
# candidate_search_summary.json), so scripts/collect_reaction_gifs.py does NOT
# apply to them (their reaction.gif lives in each Z*/ dir). The collector is for
# the SOCl2 sampled searches.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
cd "$REPO_ROOT"

if [[ "$SLURM_ARRAY_TASK_ID" == "0" ]]; then
  GROUP=zimmerman
  TREES=(
    runs/zimmerman_benchmark_v1
    runs/zimmerman_benchmark_v2
    runs/zimmerman_benchmark_v3
  )
else
  GROUP=socl2
  TREES=(
    runs/socl2_exhaustive_20260707
    runs/socl2_exhaustive_20260707_array
    runs/socl2_exhaustive_20260707_array_directenv
    runs/socl2_exhaustive_20260707_slurm_fast_nopreopt
    runs/socl2_water_20260708
    runs/socl2_water_round2_20260708
  )
fi

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

export MPLCONFIGDIR="$REPO_ROOT/runs/reaction_gifs_logs/_mplconfig_zs_${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR"

JOBS="${SLURM_CPUS_ON_NODE:-16}"

echo "=== $(date '+%F %T')  host=$(hostname)  task=$SLURM_ARRAY_TASK_ID  group=$GROUP  jobs=$JOBS ==="
echo "trees: ${TREES[*]}"
python scripts/make_reaction_gifs.py "${TREES[@]}" -j "$JOBS" --duration 1.0
rc=$?
echo "=== $(date '+%F %T')  DONE group=$GROUP  exit=$rc ==="
exit "$rc"
