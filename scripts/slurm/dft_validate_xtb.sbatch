#!/usr/bin/env bash
#SBATCH --job-name=xtbdft
#SBATCH --partition=skylake_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=runs/zimmerman_xtb_dft/logs/%x.%A_%a.out
#SBATCH --error=runs/zimmerman_xtb_dft/logs/%x.%A_%a.err

# wB97X-3c single-points WITH wavefunction-stability analysis on the MLIP
# reactant/TS/product geometries of every TS-bearing Zimmerman benchmark
# reaction. Unstable references restart as UKS, yielding stability-corrected
# reference energetics. One array task per reaction; three SPs each.
# Prepared by: python scripts/dft_validate_zimmerman.py prep --run-dir runs/zimmerman_xtb_baseline --out runs/zimmerman_xtb_dft --nproc 1

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
ORCA_DIR=/home/alatoo/.local/orca-6.1.1
MPI_DIR=/home/alatoo/.local/openmpi-4.1.8
STAB_ROOT="$REPO_ROOT/runs/zimmerman_xtb_dft"

cd "$REPO_ROOT"

# OpenMPI 4.1.8 (ORCA 6.1.1-compatible) FIRST on PATH, then ORCA.
export PATH="$MPI_DIR/bin:$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$MPI_DIR/lib:$ORCA_DIR:$ORCA_DIR/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
# OpenMPI under Slurm: allow rank placement across the task's cores.
export OMPI_MCA_rmaps_base_oversubscribe=true
export OMPI_MCA_hwloc_base_binding_policy=none
# Keep ORCA temporaries on the shared FS (node /tmp is small/full).
export TMPDIR="$STAB_ROOT/orca_scratch/$SLURM_ARRAY_JOB_ID/${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$STAB_ROOT/logs" "$TMPDIR"

mapfile -t IDS < "$STAB_ROOT/tasks.txt"
i="${SLURM_ARRAY_TASK_ID:-0}"
rid="${IDS[$i]:-}"
if [[ -z "$rid" ]]; then echo "no reaction at array index $i"; exit 0; fi
d="$STAB_ROOT/$rid"

echo "=================================================================="
echo "task $i: $rid   ->  $d"
echo "  orca=$ORCA_DIR/orca   mpirun=$(which mpirun)"
echo "=================================================================="

for geom in reactant ts product; do
  inp="$d/$geom.inp"
  outp="$d/$geom.out"
  [[ -f "$inp" ]] || { echo "[skip] no $inp"; continue; }
  if grep -q "ORCA TERMINATED NORMALLY" "$outp" 2>/dev/null; then
    echo "[skip] $geom already done"; continue
  fi
  echo "[run] $geom ..."
  ( cd "$d" && "$ORCA_DIR/orca" "$geom.inp" ) > "$outp" 2>&1 \
    || echo "[warn] $rid/$geom exited nonzero (see $outp)"
  grep -E "wavefunction is (un)?stable" "$outp" | tail -2 || true
  grep "FINAL SINGLE POINT ENERGY" "$outp" | tail -1 || true
done

rm -rf "$TMPDIR" 2>/dev/null || true
echo "done task $i ($rid)"
