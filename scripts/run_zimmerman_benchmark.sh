#!/usr/bin/env bash
# Default end-to-end Zimmerman benchmark: GPU search jobs + analysis, run together.
#
# Stage 1 (GPU array): SE-GSM search per reaction -> raw outputs, records, and
#                       per-reaction trajectory.gif/.sdf.
# Stage 2 (CPU, dependent): aggregate figures + REPORT.md, and (re)render any
#                           trajectories. Chained with afterany so it runs once
#                           the searches finish.
#
# The two stages are separate scripts on purpose: re-run Stage 2 alone any time
# to re-plot from saved outputs without re-running the (expensive) Stage 1 jobs:
#     sbatch scripts/slurm/benchmark_zimmerman_report.sbatch
#
# Usage:
#     scripts/run_zimmerman_benchmark.sh [NSHARDS]   # default 10 shards
set -euo pipefail
cd "$(dirname "$0")/.."

NSHARDS="${1:-10}"
LAST=$((NSHARDS - 1))

JID=$(BENCH_SHARD_COUNT="$NSHARDS" sbatch --parsable --export=ALL \
        --array=0-"$LAST" scripts/slurm/benchmark_zimmerman.sbatch)
echo "Stage 1 (search array) submitted: job $JID  (${NSHARDS} shards)"

RID=$(sbatch --parsable --dependency=afterany:"$JID" \
        scripts/slurm/benchmark_zimmerman_report.sbatch)
echo "Stage 2 (report) submitted:       job $RID  (runs after $JID finishes)"
echo "Report will appear at: reports/zimmerman_benchmark/REPORT.md"
