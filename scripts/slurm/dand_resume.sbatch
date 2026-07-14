#!/usr/bin/env bash
#SBATCH --job-name=dand_res
#SBATCH --partition=rome_short,milan_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=23:00:00
#SBATCH --array=0-5
#SBATCH --output=runs/dand/logs/%x.%A_%a.out
#SBATCH --error=runs/dand/logs/%x.%A_%a.err

# RESUME the dandelion tail (run_gsm[resume+timeout] -> filter -> NEB -> filter ->
# compile -> ORCA wB97X/6-31G(d) refine) on the existing 1_gsm seeds. The patched
# run_gsm skips finished seeds and KILLS any SE-GSM that hangs past DAND_GSM_TIMEOUT
# (root cause of the 12h stall: no per-job timeout, many non-converging xTB jobs).

set -uo pipefail
REPO=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
ORCA=/home/alatoo/.local/orca-6.1.1
cd "$REPO"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate ts
export PYTHONPATH="$PYGSM:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ORCA:$ORCA/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export MPLCONFIGDIR="$REPO/runs/dand/_mplconfig"
export OMP_NUM_THREADS=1
export DAND_GSM_TIMEOUT=300          # kill any single SE-GSM that hangs past 5 min
mkdir -p "$MPLCONFIGDIR"

SYS=(fluoroethylene_carbonate propylene_carbonate styrene_butadiene diphenylpentane styrene_butadiene_o2 diphenylpentane_o2)
name="${SYS[${SLURM_ARRAY_TASK_ID:-0}]}"

NW="${SLURM_CPUS_PER_TASK:-32}"
echo "################ RESUME dand tail: $name (GSM timeout=${DAND_GSM_TIMEOUT}s, $NW workers, node $(hostname)) ################"
python -u scripts/dand_bounded.py "$name" --resume --n "$NW" --orca "$ORCA/orca"

echo "################ $name DONE ################"
ls -la "$REPO/runs/dand/$name/"*.h5 2>/dev/null || echo "(no h5 produced)"
