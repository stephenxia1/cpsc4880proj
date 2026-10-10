#!/bin/bash
#SBATCH --job-name=mot-score
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Score finished runs with each benchmark's official scorer. Judges are API calls, so this
# runs on CPUs (a GPU job would sit idle and be cancelled by YCRC's utilization check).
#
#   RUN_IDS="researchqa__drtulu__r0 researchqa__qwen3__r0" sbatch scripts/slurm/score.sbatch
#   RUN_IDS="drb2__drtulu__r0" RETRY_FAILED=1 sbatch scripts/slurm/score.sbatch
#
# Afterwards $MOT_RESULTS_DIR/summary.csv has one row per run, and summary_by_system.csv
# averages replicates (r0, r1, ...) of each system on each benchmark.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/common.sh
: "${RUN_IDS:?Set RUN_IDS to run directory names under $MOT_RESULTS_DIR}"
resolve_envs

status=0
for id in $RUN_IDS; do
  "$MOT_PY" -m mot.score "$MOT_RESULTS_DIR/$id" ${RETRY_FAILED:+--retry-failed} || status=1
done
"$MOT_PY" -m mot.report "$MOT_RESULTS_DIR" > "$MOT_RESULTS_DIR/summary.csv"
"$MOT_PY" -m mot.report "$MOT_RESULTS_DIR" --by-system > "$MOT_RESULTS_DIR/summary_by_system.csv"
echo "Wrote $MOT_RESULTS_DIR/summary.csv and summary_by_system.csv (replicates averaged)"
exit $status
