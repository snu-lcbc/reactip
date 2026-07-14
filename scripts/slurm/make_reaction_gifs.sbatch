#!/usr/bin/env bash
#SBATCH --job-name=rip_rxngif
#SBATCH --partition=skylake_veryshort,milan_veryshort,rome_veryshort
#SBATCH --qos=veryshort
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=runs/reaction_gifs_logs/%x_%A_%a.out
#SBATCH --error=runs/reaction_gifs_logs/%x_%A_%a.err

# Render the combined three-panel reaction.gif (reaction movie + energy profile +
# static reactant -> product) for every SE-GSM run in three runs trees, one tree
# per array task on its own exclusive CPU node.
#
# This is pure matplotlib/imageio/rdkit rendering from raw outputs already on
# disk (grown-string XYZ + summary.json) -- no SE-GSM/MLIP recomputation and no
# GPU. --exclusive because Slurm memory accounting is disabled on these nodes
# (RealMemory=1), so grabbing the whole node is the only reliable way to secure
# its full RAM; the renderer streams frames to the GIF writer, so peak memory per
# worker is O(1) frames (a plain -j 10 on the shared login node OOM'd only because
# it held every RGBA frame of every in-flight gif at once).

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
cd "$REPO_ROOT"

TREES=(
  runs/combustion_20260707
  runs/neat_20260707
  runs/accident_allfirst_20260612
)
TREE="${TREES[$SLURM_ARRAY_TASK_ID]}"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

# One matplotlib font cache per array task (no cross-task cache race), and pin
# every math library to a single thread so the -j worker count is the ONLY
# source of parallelism (dozens of workers each spawning BLAS threads would
# oversubscribe the cores and inflate memory).
export MPLCONFIGDIR="$REPO_ROOT/runs/reaction_gifs_logs/_mplconfig_${SLURM_ARRAY_TASK_ID}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR"

# --exclusive => SLURM_CPUS_ON_NODE is the whole node's core count (28 skylake /
# 64 rome-milan). One render worker per core.
JOBS="${SLURM_CPUS_ON_NODE:-16}"

echo "=== $(date '+%F %T')  host=$(hostname)  task=$SLURM_ARRAY_TASK_ID  tree=$TREE  jobs=$JOBS ==="
python scripts/make_reaction_gifs.py "$TREE" -j "$JOBS" --overwrite --duration 1.0
rc=$?
echo "=== $(date '+%F %T')  DONE tree=$TREE  exit=$rc ==="
exit "$rc"
