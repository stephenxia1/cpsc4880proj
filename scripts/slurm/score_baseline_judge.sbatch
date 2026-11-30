#!/bin/bash
# Score DeepScholar-Bench or ResearchQA batch outputs with one open-weight judge.
#SBATCH --job-name=qwen35-judge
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
: "${DS_ROOT:?}" "${DS_BENCHMARK:?}" "${DS_OUTPUT_ROOT:?}" "${DS_SCORE_OUTPUT:?}" "${DS_JUDGE_MODEL:?}"
cd "$DS_ROOT"
BASE_Q=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3
export PYTHONPATH="$DS_ROOT/mot/scorer_shims:$BASE_Q/dependencies:$DS_ROOT"
export NLTK_DATA="$BASE_Q/nltk_data"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
PY="$DS_ROOT/.venv/bin/python"
"$PY" - <<'PY'
import json,os
from pathlib import Path
from scripts.baseline_release import load_release, released_arm, verify_artifact
release, _ = load_release()
for path in release["artifact_sha256"]:
    verify_artifact(release, path)
arm = released_arm(release)
assert os.environ.get("DS_ARM", "deepscholar") == arm
assert os.environ.get("DS_SCORE_ARMS", arm).split() == release.get("score_arms", [arm])
assert os.environ.get("DS_SCORE_METRICS", "").split() == release.get("score_metrics", [])
retry_rows = next((p["retry_rows"] for p in release["phases"]
                   if "retry_rows" in p and p["name"] == Path(os.environ["DS_OUTPUT_ROOT"]).name), None)
if retry_rows is not None or os.environ.get("DS_SCORE_ROWS"):
    assert list(map(int, os.environ.get("DS_SCORE_ROWS", "").split())) == retry_rows
runs=Path(os.environ["DS_OUTPUT_ROOT"])/"runs"/arm
assert any(runs.glob("*/outcome.json")), "No generation outcomes to evaluate"
PY
[[ ! -e "$DS_SCORE_OUTPUT" ]]
export MOT_OA_SCORER_CACHE="$DS_SUITE_ROOT/openalex-citation-cache.sqlite"
export MOT_OA_SCORER_FAILURES="$DS_OUTPUT_ROOT/openalex-failures-${DS_JUDGE_MODEL//\//__}.jsonl"
export OPENALEX_API_KEY="${OPENALEX_API_KEY:-$("$PY" -c 'from dotenv import dotenv_values; print(dotenv_values("/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj/.env").get("OPENALEX_API_KEY",""))')}"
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
if [[ "$DS_BENCHMARK" == dsbench ]]; then
  EXTRA_ARGS+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}')
fi
"$VLLM_BIN/vllm" serve "$MODEL" --served-model-name "$DS_JUDGE_MODEL" \
  "${EXTRA_ARGS[@]}" --host 127.0.0.1 --port "$PORT" --max-model-len 16384 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  > "logs/${SLURM_JOB_NAME}-vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
ready=no
for _ in $(seq 1 120); do
  kill -0 "$SERVER_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then ready=yes; break; fi
  sleep 5
done
[[ "$ready" == yes ]]
if [[ "$DS_BENCHMARK" == dsbench ]]; then
  SCORE_ROWS=()
  SCORE_METRICS=()
  read -ra SCORE_ARMS <<< "${DS_SCORE_ARMS:-${DS_ARM:-deepscholar}}"
  if [[ -n "${DS_SCORE_METRICS:-}" ]]; then
    read -ra SELECTED_METRICS <<< "$DS_SCORE_METRICS"
    SCORE_METRICS=(--metrics "${SELECTED_METRICS[@]}")
  fi
  if [[ -n "${DS_SCORE_ROW:-}" ]]; then
    [[ "$DS_SCORE_ROW" =~ ^[0-9]+$ ]]
    SCORE_ROWS=(--rows "$DS_SCORE_ROW")
  fi
  if [[ -n "${DS_SCORE_ROWS:-}" ]]; then
    [[ -z "${DS_SCORE_ROW:-}" && "$DS_SCORE_ROWS" =~ ^[0-9]+(\ [0-9]+)*$ ]]
    read -ra SELECTED_ROWS <<< "$DS_SCORE_ROWS"
    SCORE_ROWS=(--rows "${SELECTED_ROWS[@]}")
  fi
  "$PY" -m experiments.deepscholar_quality.dsbench score \
    --eval-repo /nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj/third_party/deepscholar-bench \
    --dataset-dir /nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880proj/third_party/deepscholar-bench/dataset \
    --output-root "$DS_OUTPUT_ROOT" \
    --score-output "$DS_SCORE_OUTPUT" \
    --backend "http://127.0.0.1:$PORT/v1" \
    --model-name "$DS_JUDGE_MODEL" \
    --count "${DS_COUNT:-63}" \
    "${SCORE_ROWS[@]}" \
    "${SCORE_METRICS[@]}" \
    --arms "${SCORE_ARMS[@]}"
else
  "$PY" scripts/score_researchqa_batch.py \
    --manifest "${DS_MANIFEST:?}" \
    --rubric-file "${DS_RUBRIC_FILE:?}" \
    --output-root "$DS_OUTPUT_ROOT" \
    --score-output "$DS_SCORE_OUTPUT" \
    --arm "${DS_ARM:-deepscholar}" \
    --backend "http://127.0.0.1:$PORT/v1" \
    --model-name "$DS_JUDGE_MODEL"
fi
