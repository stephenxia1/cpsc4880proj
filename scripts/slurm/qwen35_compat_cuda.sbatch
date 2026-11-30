#!/bin/bash -l
#SBATCH --job-name=qwen35-122b-compat-cuda
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/qwen35-compat-cuda-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_MODEL_SNAPSHOT:?}" "${DS_COMPAT_OUTPUT:?}" "${DS_COMPAT_RELEASE:?}"
cd "$DS_ROOT"
module load CUDA/12.8.0
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
nvcc --version
export MAX_JOBS=4
export CUDA_CACHE_PATH=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/cuda-cache
export TORCHINDUCTOR_CACHE_DIR=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/inductor-cache
export PYTHONPATH="$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
export OPENAI_AGENTS_DISABLE_TRACING=1 LITELLM_LOCAL_MODEL_COST_MAP=True
BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
"$DS_ROOT/.venv/bin/python" - <<'PY'
import hashlib,json,os
from pathlib import Path
root=Path(os.environ["DS_ROOT"])
manifest=json.loads(Path(os.environ["DS_COMPAT_RELEASE"]).read_text())
for name,digest in manifest["code_sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
PY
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
  --gpu-memory-utilization 0.85 > "logs/qwen35-compat-cuda-vllm-${SLURM_JOB_ID}.log" 2>&1 &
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
