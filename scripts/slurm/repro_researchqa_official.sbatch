#!/bin/bash
#SBATCH --job-name=mot-repro-official
#SBATCH --partition=gpu_devel  # 2 GPUs per user; education_gpu allows only 1
#SBATCH --gpus=2
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"  # not the 24 GB A5000s: an 8B model at 40k context does not fit
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00        # gpu_devel maximum; runs resume when resubmitted
#SBATCH --output=logs/%x-%j.out
#
# DR-Tulu-8B on ResearchQA through DR Tulu's own CLI and tool server, unmodified, as
# agent/scripts/auto_search.sh runs it. It is the reference our runner (mot.run with
# configs/systems/drtulu.yaml) should match; the gap between the two is what our changes
# (tool server, error handling, page-reader question) do to the score.
#
#   sbatch scripts/slurm/repro_researchqa_official.sbatch
#   SEARCH_TOOL_NAME=s2 BROWSE_TOOL_NAME=jina sbatch ...   # the paper's setup (needs Serper and Jina keys)
#   REPLICATE=1 sbatch ...                                 # another replicate
#
# Output is a normal run directory, results/researchqa__drtulu_official_<search tools>__r<N>,
# so score it like any run (on CPUs):
#   RUN_IDS="researchqa__drtulu_official_s2__r0" sbatch scripts/slurm/score.sbatch
#
# Upstream's tool server handles one call at a time, and in upstream's default error mode a
# failed tool call aborts its whole batch of 20 queries. Both make this slow and lossy;
# resubmit to fill in missing queries (generation resumes by example id).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/common.sh
LOG_DIR="${MOT_LOG_ROOT:-logs}/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
resolve_envs
source scripts/slurm/serve_lib.sh
preflight

SEARCH_TOOL_NAME="${SEARCH_TOOL_NAME:-s2-only}"   # free: Semantic Scholar for both searches
BROWSE_TOOL_NAME="${BROWSE_TOOL_NAME:-crawl4ai}" # free: local headless browser (the paper: jina)
REPLICATE="${REPLICATE:-0}"
SYSTEM="drtulu_official_${SEARCH_TOOL_NAME}"
RUN_ID="researchqa__${SYSTEM}__r${REPLICATE}"
mkdir -p "$MOT_RESULTS_DIR"
OUT="$(cd "$MOT_RESULTS_DIR" && pwd)/$RUN_ID"  # absolute: the CLI below runs from third_party/
OVERRIDES="use_browse_agent=true,search_agent_max_tool_calls=10,browse_tool_name=$BROWSE_TOOL_NAME,search_tool_name=$SEARCH_TOOL_NAME"

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
start_vllm drtulu "${GPUS[0]}"
start_vllm qwen3 "${GPUS[1]}"
start_mcp upstream

mkdir -p "$OUT"
# A run.json makes the directory look like any mot.run output to mot.score and mot.report.
"$MOT_PY" - "$OUT" "$RUN_ID" "$SYSTEM" "$REPLICATE" "$OVERRIDES" <<'EOF'
import json, os, sys, time
from pathlib import Path
out, run_id, system, replicate, overrides = sys.argv[1:]
path = Path(out) / "run.json"
if not path.exists():
    pins = Path(os.environ["MOT_THIRD_PARTY"]) / "PINS"
    path.write_text(json.dumps({
        "run_id": run_id, "benchmark": "researchqa", "replicate": int(replicate),
        "system": {"name": system, "type": "official_cli", "config_overrides": overrides},
        "system_file": "scripts/slurm/repro_researchqa_official.sbatch",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "third_party": pins.read_text().split("\n") if pins.exists() else None,
    }, indent=2))
EOF

cd "$MOT_THIRD_PARTY/dr-tulu/agent"
"$MOT_PY" workflows/auto_search_sft.py generate-dataset researchqa \
  --num-examples final_run \
  --max-concurrent 20 \
  --batch-size 20 \
  --use-cache \
  --config workflows/auto_search_sft.yaml \
  --config-overrides "$OVERRIDES,search_agent_base_url=$MOT_DRTULU_URL,browse_agent_base_url=$MOT_QWEN3_URL,mcp_port=$MOT_MCP_PORT" \
  --output "$OUT/outputs.jsonl"
echo "Done. Score with: RUN_IDS=\"$RUN_ID\" sbatch scripts/slurm/score.sbatch"
