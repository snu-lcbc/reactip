#!/usr/bin/env bash
#SBATCH --job-name=rip_fec_add46
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm_example_validation/logs/%x.%j.out
#SBATCH --error=runs/slurm_example_validation/logs/%x.%j.err

set -euo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/slurm_example_validation"
OUT_DIR="$RUN_ROOT/fec_add46_archived_geometry_cpu"
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/se-gsm/pyGSM

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export REACTIP_PYGSM_DIR="$PYGSM_DIR"
export PYTHONPATH="$PYGSM_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$RUN_ROOT/_mplconfig"

mkdir -p "$OUT_DIR" "$MPLCONFIGDIR"

python run_se_gsm.py \
  --model models/model_e1f9_l2_f32.nequip.zip \
  --xyz examples/reportable_cases/fluoroethylene_carbonate_add46_archived__C3H3FO3/reactant.xyz \
  --isomers examples/reportable_cases/fluoroethylene_carbonate_add46_archived__C3H3FO3/isomers.txt \
  --label fluoroethylene_carbonate_add46_archived \
  --reaction-label "Fluoroethylene carbonate ADD 4 6 archived candidate" \
  --formula C3H3FO3 \
  --case-kind slurm_validation \
  --source-fixture "examples/reportable_cases/fluoroethylene_carbonate_add46_archived__C3H3FO3" \
  --device cpu \
  --coord-type DLC \
  --optimizer eigenvector_follow \
  --rtype 2 \
  --num-nodes 30 \
  --max-iters 150 \
  --max-opt-steps 20 \
  --max-force 500 \
  --max-abs-energy 10000 \
  --output-dir "$OUT_DIR"
