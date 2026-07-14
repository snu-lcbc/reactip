#!/usr/bin/env bash
#SBATCH --job-name=rip_c2h3no_ts
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=runs/slurm_example_validation/logs/%x.%j.out
#SBATCH --error=runs/slurm_example_validation/logs/%x.%j.err

set -euo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/slurm_example_validation"
OUT_DIR="$RUN_ROOT/t1x_c2h3no_rxn00122_cand0010_cpu"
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
  --xyz examples/reportable_cases/t1x_c2h3no_rxn00122_cand0010__C2H3NO/reactant.xyz \
  --isomers examples/reportable_cases/t1x_c2h3no_rxn00122_cand0010__C2H3NO/isomers.txt \
  --label t1x_c2h3no_rxn00122_cand0010 \
  --reaction-label "T1x C2H3NO rxn00122 BREAK 2 3" \
  --formula C2H3NO \
  --case-kind slurm_validation \
  --source-fixture "examples/reportable_cases/t1x_c2h3no_rxn00122_cand0010__C2H3NO" \
  --device cpu \
  --coord-type DLC \
  --optimizer eigenvector_follow \
  --rtype 2 \
  --num-nodes 30 \
  --max-iters 100 \
  --max-opt-steps 20 \
  --max-force 500 \
  --max-abs-energy 10000 \
  --ID 9 \
  --output-dir "$OUT_DIR"
