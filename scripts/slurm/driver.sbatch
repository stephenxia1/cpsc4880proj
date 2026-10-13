#!/bin/bash
#SBATCH --job-name=mot-driver
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
#
# Runs a plan of jobs on the cluster, submitting each when the one before it has left the
# queue. Course accounts may have only one job queued per GPU partition (a pending job with a
# dependency counts), so a chain of GPU jobs cannot be queued up front; this driver does the
# waiting instead, and needs no connection from a laptop once submitted.
#
#   PLAN=scripts/plans/fair_v4.sh sbatch scripts/slurm/driver.sbatch
#
# A plan is a bash script using the helpers below: submit, wait_done, after_reset.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${PLAN:?Set PLAN to a plan script, e.g. scripts/plans/fair_v4.sh}"

log() { echo "$(date '+%m-%d %H:%M') $*"; }

# submit <env and sbatch args...>: runs `env ... sbatch --parsable ...`, logs and prints the id
submit() {
  local id
  id=$(env "$@" | tail -1)
  [[ "$id" =~ ^[0-9]+$ ]] || { log "submit failed: $id"; exit 1; }
  log "submitted $id: ${*: -1}" >&2
  echo "$id"
}

# wait_done <job id>: until the job has left the queue; logs its final state
wait_done() {
  while [ -n "$(squeue -h -j "$1" -o %T 2>/dev/null)" ]; do sleep 120; done
  log "job $1: $(sacct -j "$1" -X -n -o State | head -1 | tr -d ' ')" >&2
}

# after_reset: a --begin value for OpenAlex-heavy jobs; the free quota resets at 8 pm Eastern
after_reset() { if [ "$(date +%-H)" -ge 20 ]; then echo now; else echo 20:05; fi; }

log "plan $PLAN"
source "$PLAN"
log "plan done"
