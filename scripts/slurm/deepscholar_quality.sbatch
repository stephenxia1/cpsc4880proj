#!/bin/bash
# One scoped open-weight development judge. No answer generation.
#SBATCH --job-name=phi4-quality
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=logs/phi4-quality-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_QUALITY_ROOT:?}" "${DS_VLLM_BIN:?}"
: "${DS_QUALITY_OUTPUT:?}" "${DS_AUTHORIZE_JUDGE:?}"
[[ "$DS_AUTHORIZE_JUDGE" == yes ]]
cd "$DS_ROOT"
export PYTHONPATH="$DS_QUALITY_ROOT/dependencies:$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
PY="$DS_ROOT/.venv/bin/python"
MODEL="${DS_JUDGE_SNAPSHOT:-$("$PY" -c 'import json,os; from pathlib import Path; print(json.loads((Path(os.environ["DS_QUALITY_ROOT"])/"phi4-v1.model.json").read_text())["snapshot"])')}"
SERVED_MODEL="${DS_JUDGE_MODEL:-microsoft/phi-4}"
[[ ! -e "$DS_QUALITY_OUTPUT" ]]
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
"$DS_VLLM_BIN/vllm" serve "$MODEL" --served-model-name "$SERVED_MODEL" \
  --host 127.0.0.1 --port "$PORT" --max-model-len 16384 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  > "logs/phi4-quality-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 120); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
"$PY" -m experiments.deepscholar_quality.phi4 judge --root "$DS_QUALITY_ROOT" \
  --base "http://127.0.0.1:$PORT/v1" --output "$DS_QUALITY_OUTPUT" --model-name "$SERVED_MODEL"
