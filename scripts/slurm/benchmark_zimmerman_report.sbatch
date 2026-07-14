#!/usr/bin/env bash
#SBATCH --job-name=rip_zreport
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=runs/zimmerman_benchmark/logs/%x.%j.out
#SBATCH --error=runs/zimmerman_benchmark/logs/%x.%j.err

# Stage 2 (analysis) of the Zimmerman benchmark — fully decoupled from the GPU
# search jobs. Reads ONLY the saved raw outputs (no SE-GSM, no MLIP, no GPU):
#   1. render per-reaction trajectory.gif / .sdf from the pyGSM string files
#   2. aggregate figures + REPORT.md from the per-reaction records
#
# Run it standalone any time to re-plot without re-running jobs:
#   sbatch scripts/slurm/benchmark_zimmerman_report.sbatch
# Or chain it after the search array so jobs+analysis run together by default:
#   sbatch --dependency=afterany:<ARRAYJOBID> scripts/slurm/benchmark_zimmerman_report.sbatch

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
RUN_ROOT="$REPO_ROOT/runs/zimmerman_benchmark"
REPORT_DIR="$REPO_ROOT/reports/zimmerman_benchmark"

cd "$REPO_ROOT"
mkdir -p "$RUN_ROOT/logs"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate reactip
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export REACTIP_PYGSM_DIR="$PYGSM_DIR"
export PYTHONPATH="$PYGSM_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$RUN_ROOT/_mplconfig"
mkdir -p "$MPLCONFIGDIR"

echo "== rendering per-reaction trajectories (from saved outputs) =="
python scripts/render_zimmerman_trajectories.py --run-dir "$RUN_ROOT" "$@"

echo "== aggregating figures + report =="
python scripts/analyze_zimmerman_benchmark.py --run-dir "$RUN_ROOT" --report-dir "$REPORT_DIR"

echo "Report: $REPORT_DIR/REPORT.md"
