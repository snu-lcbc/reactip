#!/usr/bin/env bash
#SBATCH --job-name=rip_socl2
#SBATCH --partition=skylake_short,rome_short,milan_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:00:00
#SBATCH --output=runs/socl2_exhaustive_20260707_slurm_cpu/logs/%x.%j.out
#SBATCH --error=runs/socl2_exhaustive_20260707_slurm_cpu/logs/%x.%j.err

# SOCl2 exploratory ReactIP/SE-GSM run.
# Uses the legacy exhaustive geometric driving-coordinate enumerator and
# --sample-all, so every enumerated first-step coordinate set is run.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/socl2_exhaustive_20260707_slurm_cpu"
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCH_FLOAT32_MATMUL_PRECISION=high

mkdir -p "$RUN_ROOT/logs" "$MPLCONFIGDIR"

echo "ReactIP SOCl2 exhaustive sampled search"
echo "  repo      : $REPO_ROOT"
echo "  run root  : $RUN_ROOT"
echo "  pyGSM     : $PYGSM_DIR"
echo "  model     : $MODEL"
echo "  job id    : ${SLURM_JOB_ID:-local}"
echo "  node      : ${SLURMD_NODENAME:-unknown}"
echo "  device    : cpu"

python run_se_gsm.py \
  --model "$MODEL" \
  --smiles "O=S(Cl)Cl" \
  --smiles-seed 42 \
  --label socl2_exhaustive_20260707 \
  --reaction-label "SOCl2 exhaustive driving-coordinate search" \
  --formula SOCl2 \
  --case-kind exploratory \
  --source-fixture "SMILES O=S(Cl)Cl; exhaustive geometric driving-coordinate pool" \
  --sample-products \
  --sample-pool-strategy exhaustive \
  --sample-all \
  --sample-iterations 1 \
  --resample-top-k 1 \
  --print-top 12 \
  --sample-score-mode thermodynamic \
  --sample-min-quality completed \
  --device cpu \
  --coord-type DLC \
  --optimizer eigenvector_follow \
  --rtype 2 \
  --num-nodes 30 \
  --max-iters 100 \
  --max-opt-steps 20 \
  --max-force 500 \
  --max-abs-energy 10000 \
  --no-report \
  --output-dir "$RUN_ROOT"

echo "Done: $RUN_ROOT/candidate_search_summary.json"
