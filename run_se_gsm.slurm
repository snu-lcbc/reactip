#!/bin/bash
# SE-GSM production template. Adapt the #SBATCH headers to your scheduler;
# request one GPU (pyGSM is single-process, so more than one is wasted).
#
# Usage:
#   sbatch run_se_gsm.slurm [model-path]
#
# The string settings below are the validated production configuration used
# for every benchmark and case-study run in the paper (30 nodes, DLC
# coordinates, 500 eV/A force guard are the run_se_gsm.py defaults).
#SBATCH --job-name=reactip_se_gsm
#SBATCH --output=logs/reactip_se_gsm_%j.out
#SBATCH --partition=g4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail

REACTIP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ENV_NAME="${REACTIP_ENV:-reactip}"
MODEL_PATH="${1:-${REACTIP_MODEL:-$REACTIP_ROOT/models/model_e1f9_l2_f32.nequip.zip}}"

cd "$REACTIP_ROOT"
mkdir -p logs

# Prefer direct PATH setup over `conda activate` (which can hang on some
# compute nodes).
export PATH="$HOME/anaconda3/envs/$ENV_NAME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/anaconda3/envs/$ENV_NAME/lib:${LD_LIBRARY_PATH:-}"
# Only needed when pyGSM is not pip-installed in the environment:
if [[ -n "${REACTIP_PYGSM_DIR:-}" ]]; then
    export PYTHONPATH="$REACTIP_PYGSM_DIR:${PYTHONPATH:-}"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TORCH_FLOAT32_MATMUL_PRECISION=high

nvidia-smi -L || true

# Production string settings: 30 nodes / 100 growth iterations / 20 optimizer
# steps per cycle, DLC coordinates, find-and-climb (rtype 2), 500 eV/A force
# guard — these are the run_se_gsm.py defaults, spelled out here for clarity.
python run_se_gsm.py \
    --model  "$MODEL_PATH" \
    --xyz    examples/benchmark_cases/butadiene_ethylene_diels_alder__C6H10/reactant.xyz \
    --isomers examples/benchmark_cases/butadiene_ethylene_diels_alder__C6H10/isomers.txt \
    --device cuda \
    --num-nodes 30 \
    --max-iters 100 \
    --max-opt-steps 20 \
    --coord-type DLC \
    --optimizer eigenvector_follow \
    --rtype 2 \
    --output-dir "runs/se_gsm_${SLURM_JOB_ID}"
