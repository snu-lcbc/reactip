#!/usr/bin/env bash
#SBATCH --job-name=zimm_dft
#SBATCH --partition=skylake_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --array=0-23
#SBATCH --output=runs/zimmerman_dft/logs/%x.%A_%a.out
#SBATCH --error=runs/zimmerman_dft/logs/%x.%A_%a.err

# wB97X-3c single-points (ORCA 6.1.1) on the MLIP reactant/TS/product geometries
# of every has-TS Zimmerman benchmark reaction, to validate the MLIP barrier /
# reaction energy against the model's own training reference method.
# One array task per reaction; three closed-shell single-points each.
# Geometries + inputs are prepared by:
#   python scripts/dft_validate_zimmerman.py prep --run-dir runs/zimmerman_benchmark --out runs/zimmerman_dft

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
ORCA_DIR=/home/alatoo/.local/orca-6.1.1
MPI_DIR=/home/alatoo/.local/openmpi-4.1.8
DFT_ROOT="$REPO_ROOT/runs/zimmerman_dft"

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip 2>/dev/null || true

# OpenMPI 4.1.8 (ORCA 6.1.1-compatible) FIRST on PATH, then ORCA.
export PATH="$MPI_DIR/bin:$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$MPI_DIR/lib:$ORCA_DIR:$ORCA_DIR/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
# OpenMPI under Slurm sees one task -> "not enough slots" for nproc>1; let it
# place ranks on the cgroup's cpus-per-task cores.
export OMPI_MCA_rmaps_base_oversubscribe=true
export OMPI_MCA_hwloc_base_binding_policy=none
# Keep ORCA temporaries on the big shared /home FS (node /tmp is small/full).
export TMPDIR="$DFT_ROOT/orca_scratch/$SLURM_ARRAY_JOB_ID/${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$DFT_ROOT/logs" "$TMPDIR"

mapfile -t IDS < "$DFT_ROOT/tasks.txt"
i="${SLURM_ARRAY_TASK_ID:-0}"
rid="${IDS[$i]:-}"
if [[ -z "$rid" ]]; then echo "no reaction at array index $i"; exit 0; fi
d="$DFT_ROOT/$rid"

echo "=================================================================="
echo "task $i: $rid   ->  $d"
echo "  orca=$(which orca)   mpirun=$(which mpirun)"
echo "=================================================================="

for geom in reactant ts product; do
  inp="$d/$geom.inp"
  outp="$d/$geom.out"
  [[ -f "$inp" ]] || { echo "[skip] no $inp"; continue; }
  if grep -q "FINAL SINGLE POINT ENERGY" "$outp" 2>/dev/null; then
    echo "[skip] $geom already done"; continue
  fi
  echo "[run] $geom ..."
  ( cd "$d" && "$ORCA_DIR/orca" "$geom.inp" ) > "$outp" 2>&1 \
    || echo "[warn] $rid/$geom exited nonzero (see $outp)"
  e=$(grep "FINAL SINGLE POINT ENERGY" "$outp" | tail -1)
  echo "    $geom: $e"
done

# clean this task's scratch
rm -rf "$TMPDIR" 2>/dev/null || true
echo "done task $i ($rid)"
