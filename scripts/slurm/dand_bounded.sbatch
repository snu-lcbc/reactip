#!/usr/bin/env bash
#SBATCH --job-name=dand_bdd
#SBATCH --partition=rome_short,milan_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=23:00:00
#SBATCH --array=0-3
#SBATCH --output=runs/dand/logs/%x.%A_%a.out
#SBATCH --error=runs/dand/logs/%x.%A_%a.err

# BOUNDED dandelion run (1 lowest-energy conformer + capped random seed subset)
# for the out-of-domain / combustion systems. Full pipeline otherwise:
# SE-GSM(xTB) -> CI-NEB(xTB) -> compile xtb.h5 -> ORCA wB97X/6-31G(d) refine.
#   0 styrene_butadiene       (12 heavy, in-domain chem but big seed space)
#   1 diphenylpentane         (17 heavy, well out of domain)
#   2 styrene_butadiene_o2    (combustion; closed-shell dand -> expect failures)
#   3 diphenylpentane_o2      (combustion; closed-shell dand -> expect failures)

set -uo pipefail
REPO=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
ORCA=/home/alatoo/.local/orca-6.1.1
CAP=1000
NPROC=64
cd "$REPO"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate ts
export PYTHONPATH="$PYGSM:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ORCA:$ORCA/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export MPLCONFIGDIR="$REPO/runs/dand/_mplconfig"
export OMP_NUM_THREADS=1
mkdir -p "$MPLCONFIGDIR"

SYS=(styrene_butadiene diphenylpentane styrene_butadiene_o2 diphenylpentane_o2)
name="${SYS[${SLURM_ARRAY_TASK_ID:-0}]}"

echo "################ BOUNDED dand: $name (cap=$CAP seeds, $NPROC workers) ################"
python scripts/dand_bounded.py "$name" --cap "$CAP" --n "$NPROC" --orca "$ORCA/orca" --seed 0

echo "################ $name DONE ################"
ls -la "$REPO/runs/dand/$name/"*.h5 2>/dev/null || echo "(no h5 produced)"
