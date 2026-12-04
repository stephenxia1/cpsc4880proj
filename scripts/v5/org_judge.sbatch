#!/bin/bash
# Organization-only rescoring of every Table 1 system with one open-weight judge.
# Built from scripts/v5/score_judge.sbatch (same scorer code and venv, vLLM env and flags, judge
# snapshot, dsbench.py arguments). Differences:
#   - only the organization metric is scored;
#   - the inputs are copies of the exact judge inputs the original suite judges saw
#     (scripts/v5/org_prep.py), so DS_SUITE_RELEASE is unset and the scorer reads them from
#     --output-root instead of exporting reports again;
#   - one job runs several sessions; each session starts a fresh vLLM server, scores all arms in
#     the session's order with one scorer process, and stops the server;
#   - ORG_CACHE=off starts the server with prefix caching disabled (the original judges had it on).
# ORG_SESSIONS: space-separated "name=arm1,arm2,..." entries.
#SBATCH --job-name=org-judge
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
: "${V5_CODE:?}" "${ORG_ROOT:?}" "${ORG_TAG:?}" "${ORG_CACHE:?}" "${ORG_SESSIONS:?}" "${DS_JUDGE_MODEL:?}"
LOGS="${SLURM_SUBMIT_DIR:-$PWD}/logs"
BASE_Q=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3
EVAL=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj/third_party/deepscholar-bench
export PYTHONPATH="$V5_CODE/mot/scorer_shims:$BASE_Q/dependencies:$V5_CODE"
export NLTK_DATA="$BASE_Q/nltk_data"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
unset DS_SUITE_RELEASE MOT_OA_SCORER_CACHE MOT_OA_SCORER_FAILURES
PY="$V5_CODE/.venv/bin/python"
VLLM_BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
SLUG="${DS_JUDGE_MODEL//\//__}"
MODEL="$("$PY" -c "import json; from pathlib import Path; print(json.loads(Path('$BASE_Q/${SLUG}.model.json').read_text())['snapshot'])")"
INPUTS="$ORG_ROOT/inputs-$ORG_TAG"
[[ -d "$INPUTS/deepscholar_input" ]]
SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  SERVER_PID=""
}
trap stop_server EXIT
EXTRA_ARGS=()
if [[ "$DS_JUDGE_MODEL" == mistralai/* ]]; then
  EXTRA_ARGS=(--tokenizer-mode mistral)
fi
EXTRA_ARGS+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}')
if [[ "$ORG_CACHE" == off ]]; then
  EXTRA_ARGS+=(--no-enable-prefix-caching)
fi
for entry in $ORG_SESSIONS; do
  session=${entry%%=*}
  IFS=, read -ra ARMS <<< "${entry#*=}"
  out="$ORG_ROOT/scores/$ORG_TAG/$session"
  if [[ -f "$out/summary.json" ]] && "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status","").startswith("completed") else 1)' "$out/summary.json"; then
    echo "session $session already finished"; continue
  fi
  [[ ! -e "$out" ]] || mv "$out" "$out.partial-$(date +%s)"
  mkdir -p "$(dirname "$out")"
  PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  "$VLLM_BIN/python3.12" "$VLLM_BIN/vllm" serve "$MODEL" --served-model-name "$DS_JUDGE_MODEL" \
    "${EXTRA_ARGS[@]}" --host 127.0.0.1 --port "$PORT" --max-model-len 16384 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 \
    > "$LOGS/${SLURM_JOB_NAME}-vllm-${SLURM_JOB_ID}-${session}.log" 2>&1 &
  SERVER_PID=$!
  ready=no
  for _ in $(seq 1 240); do
    kill -0 "$SERVER_PID"
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=yes; break; fi
    sleep 5
  done
  [[ "$ready" == yes ]]
  echo "session $session: server ready (prefix caching $ORG_CACHE); arms ${ARMS[*]}"
  WORK="$ORG_ROOT/scores/.work-${SLURM_JOB_ID}-$session"
  mkdir -p "$WORK"
  (cd "$WORK" && "$PY" -m experiments.deepscholar_quality.dsbench score \
    --eval-repo "$EVAL" \
    --dataset-dir "$EVAL/dataset" \
    --output-root "$INPUTS" \
    --score-output "$out" \
    --backend "http://127.0.0.1:$PORT/v1" \
    --model-name "$DS_JUDGE_MODEL" \
    --count 63 \
    --metrics organization \
    --arms "${ARMS[@]}" > "$LOGS/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-${session}.score.log" 2>&1) \
    && echo "session $session: scored ($(date '+%H:%M'))" \
    || echo "session $session: scorer failed ($(date '+%H:%M')); see the score log"
  stop_server
done
