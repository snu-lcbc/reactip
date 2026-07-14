#!/usr/bin/env bash
#SBATCH --job-name=comb_xtb_de
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/combustion_xtb_degsm/logs/%x.%j.out
#SBATCH --error=runs/combustion_xtb_degsm/logs/%x.%j.err

# Double-ended GSM (DE-GSM) with GFN2-xTB on the TRIPLET surface, no MLIP.
# SE-GSM relaxed back to the van der Waals complex; DE-GSM is given both
# endpoints (CH4+O2 -> CH3. + HO2.) so it must trace the abstraction path and
# locate the TS. This is the proper test of whether a real QM method can run
# the open-shell combustion-initiation reaction.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
RUN_ROOT="$REPO_ROOT/runs/combustion_xtb_degsm"

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PYGSM_DIR:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p "$RUN_ROOT/logs"

run_de () {
  local name="$1" xyz="$2" mult="$3"
  local d="$RUN_ROOT/${name}_mult${mult}"
  mkdir -p "$d"
  echo "=================================================================="
  echo "DE-GSM (GFN2-xTB) $name  multiplicity=$mult"
  echo "=================================================================="
  ( cd "$d" && python "$PYGSM_DIR/bin/gsm" \
      -xyzfile "$REPO_ROOT/$xyz" \
      -mode DE_GSM \
      -package xTB_lot \
      -xTB_Hamiltonian GFN2-xTB \
      -multiplicity "$mult" \
      -charge 0 \
      -coordinate_type TRIC \
      -num_nodes 11 \
      -max_gsm_iters 100 \
      -max_opt_steps 20 \
      -CONV_TOL 0.0005 \
      -ID 0 ) > "$d/gsm.log" 2>&1 \
    || echo "[warn] $name mult$mult exited nonzero (see $d/gsm.log)"
  echo "  done: $d/gsm.log ; TS: $d/TSnode_0.xyz"
}

run_de methane examples/accident/methane_o2_de.xyz 3
run_de ethanol examples/accident/ethanol_o2_de.xyz 3

echo "DE-GSM xTB triplet runs finished. Outputs under $RUN_ROOT/<name>_mult3/"
