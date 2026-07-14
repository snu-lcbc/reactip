#!/usr/bin/env bash
#SBATCH --job-name=comb_orca_mx
#SBATCH --partition=skylake_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-6
#SBATCH --output=runs/combustion_orca_matrix/logs/%x.%A_%a.out
#SBATCH --error=runs/combustion_orca_matrix/logs/%x.%A_%a.err

# Real-DFT (ORCA) combustion matrix, parallel per task (OpenMPI 4.1.8, nproc 8).
# Fan-out across fuel x method x spin state to use idle cores efficiently --
# tiny molecules don't scale to many cores in ONE job, so we run many
# independent jobs instead. No MLIP.
#   0 methane  wB97X-3c  triplet  DE-GSM   (primary, correct spin state)
#   1 ethanol  wB97X-3c  triplet  DE-GSM   (primary)
#   2 methane  r2SCAN-3c triplet  DE-GSM   (method cross-check)
#   3 ethanol  r2SCAN-3c triplet  DE-GSM   (method cross-check)
#   4 methane  wB97X-3c  singlet  DE-GSM   (spin comparison)
#   5 ethanol  wB97X-3c  singlet  DE-GSM   (spin comparison)
#   6 ene(butene+ethene) wB97X-3c singlet SE-GSM (closed-shell DFT reference)

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
ORCA_DIR=/home/alatoo/.local/orca-6.1.1
MPI_DIR=/home/alatoo/.local/openmpi-4.1.8
RUN_ROOT="$REPO_ROOT/runs/combustion_orca_matrix"
ACC="$REPO_ROOT/examples/accident"

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

# OpenMPI 4.1.8 (ORCA 6.1.1-compatible) FIRST, then ORCA, then env.
export PATH="$MPI_DIR/bin:$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$MPI_DIR/lib:$ORCA_DIR:$ORCA_DIR/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PYGSM_DIR:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SLURM_ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
export OMP_NUM_THREADS=1   # ORCA parallelism is MPI, not OpenMP
# OpenMPI under Slurm sees only 1 task -> "not enough slots" for nproc>1.
# We have cpus-per-task cores in the cgroup; let OMPI place its ranks on them.
export OMPI_MCA_rmaps_base_oversubscribe=true
export OMPI_MCA_hwloc_base_binding_policy=none
# Put ORCA scratch on the big shared /home FS (119 TB free) instead of node /tmp,
# which is small/full on some nodes and was killing tasks. The pyGSM Orca LOT
# appends <user>/<jobid>/<taskid>/<pid> to this base.
export ORCA_SCRATCH_BASE="$RUN_ROOT/orca_scratch"

mkdir -p "$RUN_ROOT/logs" "$ORCA_SCRATCH_BASE"

#        0        1        2        3        4        5        6
MODES=( DE_GSM   DE_GSM   DE_GSM   DE_GSM   DE_GSM   DE_GSM   SE_GSM )
NAMES=( methane  ethanol  methane  ethanol  methane  ethanol  ene )
XYZS=(  methane_o2_de.xyz ethanol_o2_de.xyz methane_o2_de.xyz ethanol_o2_de.xyz methane_o2_de.xyz ethanol_o2_de.xyz ethene_pentene_ene.xyz )
ISOS=(  -        -        -        -        -        -        ethene_pentene_ene_isomers.txt )
METHS=( wb97x3c  wb97x3c  r2scan3c r2scan3c wb97x3c  wb97x3c  wb97x3c )
MULTS=( 3        3        3        3        1        1        1 )

i="${SLURM_ARRAY_TASK_ID:-0}"
mode="${MODES[$i]}"; name="${NAMES[$i]}"; xyz="$ACC/${XYZS[$i]}"
iso="${ISOS[$i]}"; meth="${METHS[$i]}"; mult="${MULTS[$i]}"
header="$ACC/orca_uks_${meth}_pal8.inp"
d="$RUN_ROOT/${name}_${meth}_mult${mult}"
mkdir -p "$d"

echo "=================================================================="
echo "task $i: $mode  $name  $meth  mult=$mult"
echo "  xyz=$xyz  header=$header  -> $d"
echo "  orca=$(which orca)   mpirun=$(which mpirun)"
echo "=================================================================="

ARGS=( -xyzfile "$xyz" -mode "$mode" -package Orca -lot_inp_file "$header"
       -multiplicity "$mult" -charge 0 -coordinate_type TRIC
       -max_gsm_iters 50 -max_opt_steps 20 -CONV_TOL 0.0005 -ID 0 )
if [[ "$mode" == "DE_GSM" ]]; then
  ARGS+=( -num_nodes 9 )
else
  ARGS+=( -num_nodes 11 -isomers "$ACC/$iso" )
fi

( cd "$d" && python "$PYGSM_DIR/bin/gsm" "${ARGS[@]}" ) > "$d/gsm.log" 2>&1 \
  || echo "[warn] task $i ($name $meth mult$mult) exited nonzero (see $d/gsm.log)"

echo "done task $i -> $d/gsm.log ; TS: $d/TSnode_0.xyz"
