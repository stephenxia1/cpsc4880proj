#!/bin/bash
#SBATCH --job-name=mot-score-local
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
#
# Score ResearchQA runs with an open model as the judge instead of gpt-4.1-mini, for
# development (tuning the harness on researchqa_dev) without OpenAI credits. Same rubric
# prompt and parsing as the official scorer; only the judge changes, so these scores are
# NOT comparable to published numbers or to official-judge scores. They are written to
# scores/summary_local.json, and the report labels them by judge.
#
#   RUN_IDS="researchqa_dev__mot_qwen3__r0 researchqa_dev__qwen3__r0" sbatch scripts/slurm/score_local_judge.sbatch
#   JUDGE_ALIAS=drtulu ... to judge with another served model (any alias in scripts/common.sh)
#   A second judge, to check the first one's ranking; MOT_JUDGE_TAG keeps its scores separate
#   (scores/summary_local_phi4.json), and phi-4 (bf16, 16k context) needs a 48 GB A40:
#   JUDGE_ALIAS=phi4 MOT_JUDGE_TAG=phi4 MOT_MAX_MODEL_LEN=16384 RUN_IDS=... #     sbatch --constraint=gpu:a40 scripts/slurm/score_local_judge.sbatch
#
# One GPU is enough, so this uses education_gpu (1 GPU per user) and leaves gpu_devel free.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/common.sh
: "${RUN_IDS:?Set RUN_IDS to run directory names under \$MOT_DATA/results}"
LOG_DIR="${MOT_LOG_ROOT:-logs}/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
resolve_envs
source scripts/slurm/serve_lib.sh

JUDGE_ALIAS="${JUDGE_ALIAS:-qwen3}"
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
start_vllm "$JUDGE_ALIAS" "${GPUS[0]}"
url_var="MOT_${JUDGE_ALIAS^^}_URL"
export MOT_JUDGE_BASE_URL="${!url_var}"
export MOT_JUDGE_MODEL="${MODEL_REPO[$JUDGE_ALIAS]}"
export MOT_SCORE_WORKERS="${MOT_SCORE_WORKERS:-16}"  # local server: no API rate limit

status=0
for id in $RUN_IDS; do
  "$MOT_PY" -m mot.score "$MOT_RESULTS_DIR/$id" || status=1
done
"$MOT_PY" -m mot.report "$MOT_RESULTS_DIR" > "$MOT_RESULTS_DIR/summary.csv"
echo "Dev scores (judge: $MOT_JUDGE_MODEL) are in scores/summary_local${MOT_JUDGE_TAG:+_$MOT_JUDGE_TAG}.json; see $MOT_RESULTS_DIR/summary.csv"
exit $status
