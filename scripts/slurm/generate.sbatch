#!/bin/bash
#SBATCH --job-name=mot-gen
#SBATCH --partition=gpu_devel  # 2 GPUs per user; education_gpu allows only 1
#SBATCH --gpus=2
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"  # not the 24 GB A5000s: an 8B model at 40k context does not fit
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00        # gpu_devel maximum; runs resume when resubmitted
#SBATCH --output=logs/%x-%j.out
#
# Generate answers on GPUs. Submit from the repo root (logs/ must exist):
#
#   RUNS="drtulu:researchqa:0" sbatch scripts/slurm/generate.sbatch
#   RUNS="drtulu:researchqa:0 qwen3:researchqa:0" PARALLEL=1 sbatch scripts/slurm/generate.sbatch
#   RUNS="mot_qwen3:researchqa:0" LIMIT=5 RUN_SUFFIX=_smoke sbatch scripts/slurm/generate.sbatch
#
# RUNS: space-separated system:benchmark:replicate; system names configs/systems/<system>.yaml,
#   benchmark is researchqa, researchqa_dev (50 validation queries for tuning), deepscholar or drb2.
# PARALLEL=1 runs them all at once (the second GPU otherwise idles behind the page reader).
# LIMIT=N only the first N items. RUN_SUFFIX appends to the run id (keep smoke tests apart).
# CONCURRENCY queries in flight per run (default 16).
#
# Bouchet limits for course accounts: gpu_devel allows 2 GPUs, 6 hours and one job per user;
# education_gpu allows 1 GPU (1 day). Two-model runs (agent + page reader) need gpu_devel;
# a run needing one model can use: sbatch --partition=education_gpu --gpus=1 --time=23:50:00.
# The job serves one model
# per GPU (DR-Tulu-8B and/or Qwen3-8B), so the RUNS in one job may need at most two models.
# Runs resume where they stopped: resubmit the same RUNS to continue.
# YCRC cancels GPU jobs that keep the GPU under 10% busy; keep CONCURRENCY high enough.
# For more KV-cache room ask for the 48 GB A40s: sbatch --constraint=gpu:a40 ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/common.sh
: "${RUNS:?Set RUNS, e.g. RUNS=\"drtulu:researchqa:0\"}"
LOG_DIR="${MOT_LOG_ROOT:-logs}/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"

resolve_envs
source scripts/slurm/serve_lib.sh
preflight

system_files=()
for r in $RUNS; do system_files+=("configs/systems/${r%%:*}.yaml"); done
mapfile -t NEEDED < <("$MOT_PY" -m mot.needs "${system_files[@]}" | sed '/^$/d')
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#NEEDED[@]} > ${#GPUS[@]} )); then
  echo "RUNS need ${#NEEDED[@]} models (${NEEDED[*]}) but the job has ${#GPUS[@]} GPU(s)" >&2
  exit 1
fi
if (( ${#NEEDED[@]} == 1 && ${#GPUS[@]} >= 2 )); then
  # One model, two GPUs: split it across both (tensor parallel) rather than idle one.
  start_vllm "${NEEDED[0]}" "$(IFS=,; echo "${GPUS[*]}")"
else
  i=0
  for alias in "${NEEDED[@]}"; do
    start_vllm "$alias" "${GPUS[$i]}"
    i=$((i + 1))
  done
fi
start_mcp

run_one() {
  local system=${1%%:*} rest=${1#*:}
  local benchmark=${rest%%:*} replicate=${rest#*:}
  local args=(--system "configs/systems/$system.yaml" --benchmark "$benchmark" --replicate "$replicate"
              --concurrency "${CONCURRENCY:-16}")
  [ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
  [ -n "${RUN_SUFFIX:-}" ] && args+=(--run-id "${benchmark}__${system}__r${replicate}${RUN_SUFFIX}")
  "$MOT_PY" -m mot.run "${args[@]}"
}

status=0
if [ "${PARALLEL:-0}" = 1 ]; then
  pids=()
  for r in $RUNS; do
    run_one "$r" > "$LOG_DIR/run_${r//:/_}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
else
  for r in $RUNS; do
    run_one "$r" 2>&1 | tee "$LOG_DIR/run_${r//:/_}.log" || status=1
  done
fi
echo "Done. Score with: RUN_IDS=\"...\" sbatch scripts/slurm/score.sbatch"
exit $status
