#!/usr/bin/env bash
#SBATCH --job-name=rip_combustion
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/combustion_initiation/logs/%x.%j.out
#SBATCH --error=runs/combustion_initiation/logs/%x.%j.err

# Combustion-initiation (H-abstraction by O2) SE-GSM on small, in-domain fuels.
# Most logical driving force for low-T combustion initiation:
#   RH + O2 -> R. + HO2.   (BREAK C-H, ADD O-H) at the weakest C-H bond.
# Channels come from scripts/combustion_driving_coords.py (curated pool).
#   methane : aliphatic C-H            (CH4 + O2 -> CH3. + HO2.)
#   ethanol : alpha-to-OH C-H (weakest) (CH3CH2OH + O2 -> CH3C.HOH + HO2.)
# Both reactants are <=5 heavy atoms (in the ReactIP <=8-heavy-atom domain) and
# closed-shell (even electron count). Run on CPU; these systems take minutes.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
RUN_ROOT="$REPO_ROOT/runs/combustion_initiation"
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
  echo "Combustion initiation: $name"
  echo "  reactant: $xyz"
  echo "  pool    : $pool"
  echo "=================================================================="
  python run_se_gsm.py \
    --model "$MODEL" \
    --xyz "$xyz" \
    --label "$label" \
    --reaction-label "$name combustion initiation (H-abstraction by O2)" \
    --formula "$formula" \
    --case-kind combustion_initiation \
    --source-fixture "$pool" \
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

# Methane first (smallest, cleanest), then ethanol.
run_case methane_o2 examples/accident/methane_o2.xyz examples/accident/methane_o2_pool.json CH4O2 methane_o2_combustion
run_case ethanol_o2 examples/accident/ethanol_o2.xyz examples/accident/ethanol_o2_pool.json C2H6O3 ethanol_o2_combustion

echo "Done. Summaries:"
echo "  $RUN_ROOT/methane_o2/candidate_search_summary.json"
echo "  $RUN_ROOT/ethanol_o2/candidate_search_summary.json"
