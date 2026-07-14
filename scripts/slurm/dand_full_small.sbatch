#!/usr/bin/env bash
#SBATCH --job-name=dand_small
#SBATCH --partition=rome_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=23:00:00
#SBATCH --array=0-1
#SBATCH --output=runs/dand/logs/%x.%A_%a.out
#SBATCH --error=runs/dand/logs/%x.%A_%a.err

# Full ORIGINAL dandelion workflow (sample = SE-GSM/xTB + CI-NEB/xTB, then DFT
# refine = ORCA wB97X/6-31G(d)) for the two in-domain (<=8 heavy atom) systems.
# Embarrassingly parallel: 64 workers per node (one full rome node each).
#   task 0: fluoroethylene_carbonate (342 seeds)
#   task 1: propylene_carbonate      (474 seeds)

set -uo pipefail
REPO=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
ORCA=/home/alatoo/.local/orca-6.1.1
NPROC=64
cd "$REPO"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate ts                       # has dandelion + pyGSM (gsm) + xtb + ase3.22 + orca-ASE
export PYTHONPATH="$PYGSM:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ORCA:$ORCA/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export MPLCONFIGDIR="$REPO/runs/dand/_mplconfig"
export OMP_NUM_THREADS=1                 # parallelism is across jobs, ORCA/xTB serial per worker
mkdir -p "$MPLCONFIGDIR"

SYS=(fluoroethylene_carbonate propylene_carbonate)
name="${SYS[${SLURM_ARRAY_TASK_ID:-0}]}"
WD="$REPO/runs/dand/$name"

echo "################ $name : dand sample (SE-GSM xTB + CI-NEB xTB) ################"
dand sample -i "$WD/0_reactants/" -n "$NPROC"

echo "################ $name : dand refine (ORCA wB97X/6-31G(d)) ################"
if [[ -f "$WD/xtb.h5" ]]; then
  dand refine -i "$WD" -n "$NPROC" --orca "$ORCA/orca"
else
  echo "[warn] $WD/xtb.h5 not produced by sample stage; skipping refine"
fi

echo "################ $name DONE ################"
echo "xtb samples : $WD/xtb.h5"
echo "DFT samples : $WD/wb97x.h5"
