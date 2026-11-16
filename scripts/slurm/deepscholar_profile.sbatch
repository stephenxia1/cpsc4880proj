#!/bin/bash
# One-case empirical profiling of the paper's stage/query/result limits.
#SBATCH --job-name=deepscholar-profile
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=logs/deepscholar-profile-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_BUNDLE:?}" "${DS_OUTPUT:?}" "${DS_TOKENIZER:?}"
: "${DS_MODEL_SNAPSHOT:?}" "${DS_VLLM_BIN:?}" "${DS_AUTHORIZE_LIVE:?}"
[[ "$DS_AUTHORIZE_LIVE" == yes ]]
cd "$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OPENAI_AGENTS_DISABLE_TRACING=1 DO_NOT_TRACK=1
PY="$DS_ROOT/.venv/bin/python"
"$PY" -m experiments.deepscholar_baseline.launch check --bundle "$DS_BUNDLE"
[[ ! -e "$DS_OUTPUT" ]]
mkdir -p "$(dirname "$DS_OUTPUT")"
"$PY" -m experiments.deepscholar_baseline.launch provider-check \
  --bundle "$DS_BUNDLE" --output "${DS_OUTPUT}.provider-preflight.json"
[[ -f "$DS_TOKENIZER" && -d "$DS_MODEL_SNAPSHOT" ]]
[[ "$(basename "$DS_MODEL_SNAPSHOT")" == b968826d9c46dd6066d109eabc6255188de91218 ]]
"$DS_VLLM_BIN/python" -c 'import importlib.metadata; assert importlib.metadata.version("vllm") == "0.19.1"'
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
SERVER_PID=""
SAMPLER_PID=""
cleanup() {
  if [[ -n "$SAMPLER_PID" ]]; then kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true; fi
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
date -u +%Y-%m-%dT%H:%M:%SZ > "${DS_OUTPUT}.server-start.utc"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?}" \
  --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
  --format=csv --loop=5 > "${DS_OUTPUT}.gpu.csv" &
SAMPLER_PID=$!
"$DS_VLLM_BIN/vllm" serve "$DS_MODEL_SNAPSHOT" \
  --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port "$PORT" \
  --max-model-len 40960 --dtype auto --gpu-memory-utilization 0.85 \
  > "logs/deepscholar-profile-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 120); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
date -u +%Y-%m-%dT%H:%M:%SZ > "${DS_OUTPUT}.server-ready.utc"
"$PY" -m experiments.deepscholar_baseline.launch execute \
  --bundle "$DS_BUNDLE" --output "$DS_OUTPUT" --tokenizer "$DS_TOKENIZER" \
  --provider-preflight "${DS_OUTPUT}.provider-preflight.json" \
  --backend "http://127.0.0.1:$PORT/v1" --authorize-live
