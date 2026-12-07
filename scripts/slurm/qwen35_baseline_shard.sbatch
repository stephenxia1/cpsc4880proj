#!/bin/bash -l
# One 4xH200 shard running unmodified DeepScholar-base on Qwen3.5-122B (1M token cap).
#SBATCH --job-name=qwen35-base
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_MANIFEST:?}" "${DS_START:?}" "${DS_END:?}" "${DS_OUTPUT_ROOT:?}" "${DS_CONFIG:?}" "${DS_SUITE_RELEASE:?}" "${DS_SUITE_SHA256:?}" "${DS_SUITE_ROOT:?}"
cd "$DS_ROOT"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
source scripts/slurm/qwen35_build_env.sh
export DS_AUTHORIZE_LIVE=yes
export DS_RETRIEVAL_STATE="$DS_SUITE_ROOT/arxiv-transport"
PY="$DS_ROOT/.venv/bin/python"
if [[ "${DS_SEARCH_BACKEND:-arxiv}" == openalex || "${DS_ARM:-deepscholar}" == planner_tools || "${DS_ARM:-deepscholar}" == planner_search_hop || "${DS_ARM:-deepscholar}" == planner_augmented_hop || "${DS_ARM:-deepscholar}" == postfilter_hop || "${DS_ARM:-deepscholar}" == facet_mot || "${DS_ARM:-deepscholar}" == facet_mot_outline || "${DS_ARM:-deepscholar}" == facet_mot_v2 || "${DS_ARM:-deepscholar}" == facet_mot_v3 || "${DS_ARM:-deepscholar}" == facet_mot_v4 || "${DS_ARM:-deepscholar}" == facet_mot_v4_no_outline || "${DS_ARM:-deepscholar}" == facet_mot_v5 ]]; then
  export OPENALEX_API_KEY="${OPENALEX_API_KEY:-$("$PY" -c 'import os; from dotenv import dotenv_values; print(dotenv_values(os.environ.get("DS_ENV_FILE", ".env")).get("OPENALEX_API_KEY") or "")')}"
  [[ -n "$OPENALEX_API_KEY" ]]
fi
SNAPSHOT="$("$PY" -c 'from scripts.baseline_release import load_release; print(load_release()[1])')"
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
"$BIN/vllm" serve "$SNAPSHOT" --served-model-name Qwen/Qwen3.5-122B-A10B \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 4 --dtype bfloat16 \
  --language-model-only --max-model-len 40960 --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 > "logs/${SLURM_JOB_NAME}-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 240); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
run_shard() {
  "$PY" scripts/run_baseline_shard.py \
  --manifest "$DS_MANIFEST" \
  --start "$DS_START" \
  --end "$DS_END" \
  --output-root "$DS_OUTPUT_ROOT" \
  --config "$DS_CONFIG" \
  --tokenizer "$SNAPSHOT/tokenizer.json" \
  --backend "http://127.0.0.1:$PORT/v1" \
  --max-tokens "${DS_MAX_TOKENS:-1000000}"
}
if [[ "${DS_ACQUISITION_PILOT:-}" == yes ]]; then
  pilot_status=0
  DS_PILOT_POLICY=search run_shard || pilot_status=1
  DS_PILOT_POLICY=hop_fallback run_shard || pilot_status=1
  "$PY" -m scripts.build_hop_pilot_review "$DS_SUITE_ROOT"
  exit "$pilot_status"
else
  run_shard
fi
