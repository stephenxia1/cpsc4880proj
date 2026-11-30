#!/bin/bash -l
# One four-H200 server per arm; two independent arms may run concurrently.
#SBATCH --job-name=qwen35-comparison
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/qwen35-comparison-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_ARM:?}" "${DS_RUN_PREFIX:?}" "${DS_RUN_MANIFEST:?}"
cd "$DS_ROOT"
STOP="$DS_ROOT/results/$DS_RUN_PREFIX-STOP"
SERVER_PID=""
cleanup() {
  status=$?
  if [[ "$status" != 0 ]]; then
    printf 'Job %s arm %s failed; stop new cases.\n' "$SLURM_JOB_ID" "$DS_ARM" > "$STOP"
  fi
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
[[ ! -e "$STOP" ]] || exit 0
source scripts/slurm/qwen35_build_env.sh
export DS_AUTHORIZE_LIVE=yes
# Validate the comparison's own model, kernel, and code provenance.
PY="$DS_ROOT/.venv/bin/python"
SNAPSHOT="$("$PY" - <<'PY'
import json,os
from pathlib import Path
from scripts.run_qwen35_case import verify_release
root=Path(os.environ["DS_ROOT"])
m=json.loads(Path(os.environ["DS_RUN_MANIFEST"]).read_text())
print(verify_release(root,m))
PY
)"
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
"$BIN/vllm" serve "$SNAPSHOT" --served-model-name Qwen/Qwen3.5-122B-A10B \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 4 --dtype bfloat16 \
  --language-model-only --max-model-len 40960 --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 > "logs/qwen35-comparison-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 240); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
for case in q1 q2 q3; do
  [[ ! -e "$STOP" ]] || break
  bundle="$DS_ROOT/releases/$DS_RUN_PREFIX-$case-$DS_ARM"
  output="$DS_ROOT/results/$DS_RUN_PREFIX-$case-$DS_ARM-r0"
  "$PY" -m experiments.deepscholar_baseline.launch provider-check \
    --bundle "$bundle" --output "$output.provider-preflight.json"
  "$PY" scripts/run_qwen35_case.py --bundle "$bundle" --output "$output" \
    --provider-preflight "$output.provider-preflight.json" \
    --backend "http://127.0.0.1:$PORT/v1"
done
