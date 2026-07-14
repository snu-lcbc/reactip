#!/usr/bin/env bash
#SBATCH --job-name=rip_socl2_fast
#SBATCH --partition=skylake_veryshort,rome_veryshort,milan_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=runs/socl2_exhaustive_20260707_slurm_fast_nopreopt/logs/%x.%j.out
#SBATCH --error=runs/socl2_exhaustive_20260707_slurm_fast_nopreopt/logs/%x.%j.err

# Fast SOCl2 exploratory ReactIP/SE-GSM run.
# This still uses --sample-pool-strategy exhaustive and --sample-all, so every
# first-step geometric driving-coordinate candidate is attempted. The GSM
# settings are intentionally bounded for a quick cluster-side scan.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/socl2_exhaustive_20260707_slurm_fast_nopreopt"
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
MODEL="$REPO_ROOT/models/model_e1f9_l2_f32.nequip.zip"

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$RUN_ROOT/logs" "$MPLCONFIGDIR"

echo "Fast ReactIP SOCl2 exhaustive sampled search"
echo "  repo      : $REPO_ROOT"
echo "  run root  : $RUN_ROOT"
echo "  pyGSM     : $PYGSM_DIR"
echo "  model     : $MODEL"
echo "  job id    : ${SLURM_JOB_ID:-local}"
echo "  node      : ${SLURMD_NODENAME:-unknown}"
echo "  device    : cpu"

python -u run_se_gsm.py \
  --model "$MODEL" \
  --smiles "O=S(Cl)Cl" \
  --smiles-seed 42 \
  --label socl2_exhaustive_20260707_fast \
  --reaction-label "SOCl2 exhaustive driving-coordinate fast scan" \
  --formula SOCl2 \
  --case-kind exploratory_fast \
  --source-fixture "SMILES O=S(Cl)Cl; exhaustive geometric driving-coordinate pool" \
  --sample-products \
  --sample-pool-strategy exhaustive \
  --sample-all \
  --sample-iterations 1 \
  --resample-top-k 1 \
  --print-top 12 \
  --sample-score-mode thermodynamic \
  --sample-min-quality finite \
  --device cpu \
  --coord-type DLC \
  --optimizer lbfgs \
  --rtype 2 \
  --num-nodes 8 \
  --max-iters 5 \
  --max-opt-steps 5 \
  --no-pre-opt \
  --max-force 500 \
  --max-abs-energy 10000 \
  --no-report \
  --output-dir "$RUN_ROOT"

echo "Done: $RUN_ROOT/candidate_search_summary.json"
