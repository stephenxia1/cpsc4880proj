#!/bin/bash -l
#SBATCH --job-name=qwen35-122b-compat-build
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/qwen35-compat-build-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_MODEL_SNAPSHOT:?}" "${DS_COMPAT_OUTPUT:?}" "${DS_COMPAT_RELEASE:?}"
cd "$DS_ROOT"
source scripts/slurm/qwen35_build_env.sh
"$BIN/python" scripts/qwen35_kernel_check.py check
PORT="$("$DS_ROOT/.venv/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv > "$DS_COMPAT_OUTPUT/gpus.csv"
"$BIN/vllm" serve "$DS_MODEL_SNAPSHOT" --served-model-name Qwen/Qwen3.5-122B-A10B \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 4 --dtype bfloat16 \
  --language-model-only --max-model-len 40960 --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 > "logs/qwen35-compat-build-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 240); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
export DS_COMPAT_BACKEND="http://127.0.0.1:$PORT/v1"
"$DS_ROOT/.venv/bin/python" scripts/qwen35_compat.py
