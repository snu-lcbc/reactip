#!/usr/bin/env bash
#SBATCH --job-name=comb_orca_de
#SBATCH --partition=skylake_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=runs/combustion_orca_degsm/logs/%x.%A_%a.out
#SBATCH --error=runs/combustion_orca_degsm/logs/%x.%A_%a.err

# Double-ended GSM with REAL unrestricted DFT (ORCA, UKS r2SCAN-3c), NO MLIP,
# on the TRIPLET surface (multiplicity 3) -- the proper open-shell treatment for
# RH + 3O2 -> R. + HO2.. This is the test the MLIP (no spin) and semiempirical
# xTB (SCF failures / collapsed product) could not pass.
#   task 0: methane + O2   task 1: ethanol + O2
# Submitted as an array so SLURM_ARRAY_JOB_ID is set (pyGSM's Orca LOT derives its
# /tmp scratch from it) and both fuels run in parallel on separate nodes.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
ORCA_DIR=/home/alatoo/.local/orca-6.1.1
RUN_ROOT="$REPO_ROOT/runs/combustion_orca_degsm"

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

# ORCA must be on PATH (pyGSM's Orca LOT calls `which orca`) + its libs on LD path.
export PATH="$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$ORCA_DIR:$ORCA_DIR/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PYGSM_DIR:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Belt-and-braces: the LOT reads SLURM_ARRAY_JOB_ID (set for arrays) else PBS_JOBID.
export SLURM_ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
export OMP_NUM_THREADS=1   # ORCA run serial (system MPI 4.0.3 != ORCA 6.1.1 MPI)

mkdir -p "$RUN_ROOT/logs"

NAMES=(methane ethanol)
XYZS=(examples/accident/methane_o2_de.xyz examples/accident/ethanol_o2_de.xyz)
i="${SLURM_ARRAY_TASK_ID:-0}"
name="${NAMES[$i]}"
xyz="${XYZS[$i]}"
d="$RUN_ROOT/${name}_mult3"
mkdir -p "$d"

echo "=================================================================="
echo "DE-GSM + ORCA (UKS r2SCAN-3c)  $name  multiplicity=3"
echo "  reactant/product: $xyz   -> $d"
echo "  orca: $(which orca)"
echo "=================================================================="

( cd "$d" && python "$PYGSM_DIR/bin/gsm" \
    -xyzfile "$REPO_ROOT/$xyz" \
    -mode DE_GSM \
    -package Orca \
    -lot_inp_file "$REPO_ROOT/examples/accident/orca_uks_r2scan3c.inp" \
    -multiplicity 3 \
    -charge 0 \
    -coordinate_type TRIC \
    -num_nodes 9 \
    -max_gsm_iters 50 \
    -max_opt_steps 20 \
    -CONV_TOL 0.0005 \
    -ID 0 ) > "$d/gsm.log" 2>&1 \
  || echo "[warn] $name exited nonzero (see $d/gsm.log)"

echo "done: $d/gsm.log ; TS: $d/TSnode_0.xyz"
