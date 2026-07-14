#!/usr/bin/env bash
#SBATCH --job-name=rip_comb_triplet
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/combustion_initiation_triplet/logs/%x.%j.out
#SBATCH --error=runs/combustion_initiation_triplet/logs/%x.%j.err

# Combustion initiation on the *triplet* surface (multiplicity 3) -- the
# chemically-correct spin state for RH + 3O2 -> R. + HO2..
# NOTE: the ReactIP NequIP MLIP has no spin input (energy/forces are a function
# of geometry+species only), so multiplicity is bookkeeping; results are expected
# to be IDENTICAL to the singlet (mult=1) runs. This run exists to demonstrate
# exactly that out-of-domain behaviour now that the (0,1,0)-only guard is relaxed.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/combustion_initiation_triplet"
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

mkdir -p "$RUN_ROOT/logs" "$MPLCONFIGDIR"

run_case () {
  local name="$1" xyz="$2" pool="$3" formula="$4" label="$5"
  echo "=================================================================="
  echo "Triplet combustion initiation: $name (multiplicity=3)"
  echo "=================================================================="
  python run_se_gsm.py \
    --model "$MODEL" \
    --xyz "$xyz" \
    --label "$label" \
    --reaction-label "$name triplet combustion initiation (H-abstraction by 3O2)" \
    --formula "$formula" \
    --case-kind combustion_initiation_triplet \
    --source-fixture "$pool" \
    --multiplicity 3 \
    --sample-products \
    --sample-pool-file "$pool" \
    --sample-iterations 1 \
    --sample-min-quality finite \
    --sample-score-mode thermodynamic \
    --print-top 5 \
    --device cpu \
    --coord-type DLC \
    --optimizer eigenvector_follow \
    --rtype 2 \
    --num-nodes 30 \
    --max-iters 150 \
    --max-opt-steps 20 \
    --max-force 500 \
    --max-abs-energy 10000 \
    --no-report \
    --output-dir "$RUN_ROOT/$name" \
    || echo "[warn] $name exited nonzero (see candidate_search_summary.json for partial results)"
}

run_case methane_o2 examples/accident/methane_o2.xyz examples/accident/methane_o2_pool.json CH4O2 methane_o2_triplet
run_case ethanol_o2 examples/accident/ethanol_o2.xyz examples/accident/ethanol_o2_pool.json C2H6O3 ethanol_o2_triplet

echo "Done. Triplet summaries under $RUN_ROOT/{methane_o2,ethanol_o2}/candidate_search_summary.json"
