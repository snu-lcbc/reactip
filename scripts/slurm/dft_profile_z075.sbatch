#!/usr/bin/env bash
#SBATCH --job-name=z075_prof
#SBATCH --partition=skylake_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=runs/zimmerman_dft_profile_z075/logs/%x.%j.out
set -uo pipefail
REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
ORCA_DIR=/home/alatoo/.local/orca-6.1.1
MPI_DIR=/home/alatoo/.local/openmpi-4.1.8
D="$REPO_ROOT/runs/zimmerman_dft_profile_z075"
cd "$REPO_ROOT"
export PATH="$MPI_DIR/bin:$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$MPI_DIR/lib:$ORCA_DIR:$ORCA_DIR/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export TMPDIR="$D/orca_scratch"
mkdir -p "$TMPDIR"
for k in 0 1 2 3 4 5 6 7; do
  inp="$D/node_$k.inp"; outp="$D/node_$k.out"
  if grep -q "FINAL SINGLE POINT ENERGY" "$outp" 2>/dev/null; then echo "[skip] node $k"; continue; fi
  echo "[run] node $k"
  ( cd "$D" && "$ORCA_DIR/orca" "node_$k.inp" ) > "$outp" 2>&1 || echo "[warn] node $k nonzero"
  grep "FINAL SINGLE POINT ENERGY" "$outp" | tail -1
done
rm -rf "$TMPDIR" 2>/dev/null || true
echo done
