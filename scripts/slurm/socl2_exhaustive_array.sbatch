#!/usr/bin/env bash
#SBATCH --job-name=rip_socl2_arr
#SBATCH --partition=skylake_veryshort,rome_veryshort,milan_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=runs/socl2_exhaustive_20260707_array/logs/%x.%A_%a.out
#SBATCH --error=runs/socl2_exhaustive_20260707_array/logs/%x.%A_%a.err

# One Slurm task per exhaustive SOCl2 driving-coordinate candidate. This avoids
# a single slow/failed coordinate blocking the rest of the exhaustive screen.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/socl2_exhaustive_20260707_array"
INPUT_ROOT="$RUN_ROOT/input"
RESULT_ROOT="$RUN_ROOT/results"
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
MODEL="$REPO_ROOT/models/model_e1f9_l2_f32.nequip.zip"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CAND_ID="$(printf 'cand_%04d' "$((TASK_ID + 1))")"
XYZ="$INPUT_ROOT/reactant.xyz"
ISOMERS="$INPUT_ROOT/$CAND_ID/isomers.txt"
OUT_DIR="$RESULT_ROOT/$CAND_ID"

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

mkdir -p "$RUN_ROOT/logs" "$RESULT_ROOT" "$OUT_DIR" "$MPLCONFIGDIR"

echo "ReactIP SOCl2 exhaustive array task"
echo "  job id    : ${SLURM_JOB_ID:-local}"
echo "  task id   : $TASK_ID"
echo "  candidate : $CAND_ID"
echo "  node      : ${SLURMD_NODENAME:-unknown}"
echo "  xyz       : $XYZ"
echo "  isomers   : $ISOMERS"
echo "  output    : $OUT_DIR"
echo "  coords    : $(tr '\n' ';' < "$ISOMERS")"

python -u run_se_gsm.py \
  --model "$MODEL" \
  --xyz "$XYZ" \
  --isomers "$ISOMERS" \
  --label "socl2_${CAND_ID}" \
  --reaction-label "SOCl2 exhaustive $CAND_ID" \
  --formula SOCl2 \
  --case-kind socl2_exhaustive_array \
  --source-fixture "$ISOMERS" \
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
  --output-dir "$OUT_DIR"

echo "Done: $OUT_DIR/summary.json"
