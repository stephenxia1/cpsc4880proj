#!/bin/bash
# Rescore the summary-retained (v5) DeepScholar-Bench reports with one open-weight judge, using
# the repaired scorer that scored the other Table 1 rows. A copy of the teammate's
# scripts/slurm/score_baseline_judge.sbatch (commit 2816e7b) with these changes only:
#   - scorer code and venv: the v4 suite's frozen code folder, read-only (its scorer files are
#     byte-identical to 2816e7b's; scripts/v5/prep_rescore.py checks this);
#   - the reports, exports, OpenAlex cache and scores live in our scratch (V5_* variables);
#   - the suite-release checks are dropped: the v5 release pins the stale checkout's scorer
#     files, which is the fault being repaired;
#   - OPENALEX_API_KEY comes from this checkout's .env (exported by scripts/common.sh).
#   - the vLLM readiness wait is 20 minutes instead of 10 (cold compile cache on this account);
#   - the scorer runs from a work folder in our scratch, not from the read-only code folder
#     (dsbench.py takes only absolute paths; the code is found through PYTHONPATH as before).
#   - vLLM is started through the env's own interpreter: the launcher's first line names the
#     teammate's home folder, which this account cannot read (job 35642330 failed on it).
# vLLM flags, dsbench.py arguments, the OpenAlex shim, eval repo, dataset and judge snapshots
# are unchanged.
#SBATCH --job-name=v5-judge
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
: "${V5_CODE:?}" "${V5_OUTPUT_ROOT:?}" "${V5_SCORE_OUTPUT:?}" "${V5_CACHE:?}" "${V5_ARMS:?}" "${DS_JUDGE_MODEL:?}"
: "${OPENALEX_API_KEY:?OPENALEX_API_KEY must come from .env}"
LOGS="${SLURM_SUBMIT_DIR:-$PWD}/logs"
BASE_Q=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3
EVAL=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj/third_party/deepscholar-bench
export PYTHONPATH="$V5_CODE/mot/scorer_shims:$BASE_Q/dependencies:$V5_CODE"
export NLTK_DATA="$BASE_Q/nltk_data"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
# dsbench.py reads DS_SUITE_RELEASE only as a flag: set, each judge keeps its report exports
# inside its own score folder, as the suite judges did.
export DS_SUITE_RELEASE=private-exports
PY="$V5_CODE/.venv/bin/python"
[[ ! -e "$V5_SCORE_OUTPUT" ]]
export MOT_OA_SCORER_CACHE="$V5_CACHE"
export MOT_OA_SCORER_FAILURES="${V5_SCORE_OUTPUT}.openalex-failures.jsonl"
VLLM_BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
SLUG="${DS_JUDGE_MODEL//\//__}"
MODEL="$("$PY" -c "import json; from pathlib import Path; print(json.loads(Path('$BASE_Q/${SLUG}.model.json').read_text())['snapshot'])")"
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
EXTRA_ARGS=()
if [[ "$DS_JUDGE_MODEL" == mistralai/* ]]; then
  EXTRA_ARGS=(--tokenizer-mode mistral)
fi
EXTRA_ARGS+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}')
"$VLLM_BIN/python3.12" "$VLLM_BIN/vllm" serve "$MODEL" --served-model-name "$DS_JUDGE_MODEL" \
  "${EXTRA_ARGS[@]}" --host 127.0.0.1 --port "$PORT" --max-model-len 16384 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  > "$LOGS/${SLURM_JOB_NAME}-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 240); do   # up to 20 min: this account has a cold vLLM compile cache
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
read -ra SCORE_ARMS <<< "$V5_ARMS"
SCORE_ROWS=()
if [[ -n "${V5_ROWS:-}" ]]; then
  [[ "$V5_ROWS" =~ ^[0-9]+(\ [0-9]+)*$ ]]
  read -ra SELECTED_ROWS <<< "$V5_ROWS"
  SCORE_ROWS=(--rows "${SELECTED_ROWS[@]}")
fi
SCORE_METRICS=()
if [[ -n "${V5_METRICS:-}" ]]; then
  read -ra SELECTED_METRICS <<< "$V5_METRICS"
  SCORE_METRICS=(--metrics "${SELECTED_METRICS[@]}")
fi
WORK="$(dirname "$V5_SCORE_OUTPUT")/.work-${SLURM_JOB_ID}"
mkdir -p "$WORK"
cd "$WORK"
"$PY" -m experiments.deepscholar_quality.dsbench score \
  --eval-repo "$EVAL" \
  --dataset-dir "$EVAL/dataset" \
  --output-root "$V5_OUTPUT_ROOT" \
  --score-output "$V5_SCORE_OUTPUT" \
  --backend "http://127.0.0.1:$PORT/v1" \
  --model-name "$DS_JUDGE_MODEL" \
  --count 63 \
  "${SCORE_ROWS[@]}" \
  "${SCORE_METRICS[@]}" \
  --arms "${SCORE_ARMS[@]}"
