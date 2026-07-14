#!/usr/bin/env bash
#SBATCH --job-name=comb_xtb
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/combustion_xtb/logs/%x.%j.out
#SBATCH --error=runs/combustion_xtb/logs/%x.%j.err

# Combustion initiation with ORIGINAL pyGSM + a real QM method (GFN2-xTB), NO MLIP.
# H-abstraction by O2:  RH + O2 -> R. + HO2.   (BREAK C-H, ADD O-H)
# xTB is a self-consistent electronic-structure method with a true spin channel
# (uhf = multiplicity-1), so it CAN describe the open-shell triplet surface that
# the singlet-only ReactIP MLIP could not. Run each fuel on the chemically-correct
# triplet (mult=3) AND the singlet (mult=1) for a direct comparison.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
RUN_ROOT="$REPO_ROOT/runs/combustion_xtb"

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

run_case () {
  local name="$1" xyz="$2" iso="$3" mult="$4"
  local d="$RUN_ROOT/${name}_mult${mult}"
  mkdir -p "$d"
  echo "=================================================================="
  echo "QM (GFN2-xTB) SE-GSM: $name  multiplicity=$mult  (uhf=$((mult-1)))"
  echo "  reactant: $xyz   isomers: $iso   -> $d"
  echo "=================================================================="
  ( cd "$d" && python "$PYGSM_DIR/bin/gsm" \
      -xyzfile "$REPO_ROOT/$xyz" \
      -isomers "$REPO_ROOT/$iso" \
      -mode SE_GSM \
      -package xTB_lot \
      -xTB_Hamiltonian GFN2-xTB \
      -multiplicity "$mult" \
      -charge 0 \
      -coordinate_type DLC \
      -num_nodes 30 \
      -max_gsm_iters 150 \
      -max_opt_steps 20 \
      -CONV_TOL 0.0005 \
      -ID 0 ) > "$d/gsm.log" 2>&1 \
    || echo "[warn] $name mult$mult exited nonzero (see $d/gsm.log)"
  echo "  done: $d/gsm.log ; TS: $d/TSnode_0.xyz"
}

run_case methane examples/accident/methane_o2.xyz examples/accident/methane_o2_isomers.txt 3
run_case methane examples/accident/methane_o2.xyz examples/accident/methane_o2_isomers.txt 1
run_case ethanol examples/accident/ethanol_o2.xyz examples/accident/ethanol_o2_isomers.txt 3
run_case ethanol examples/accident/ethanol_o2.xyz examples/accident/ethanol_o2_isomers.txt 1

echo "All xTB combustion runs finished. Outputs under $RUN_ROOT/<name>_mult<m>/"
