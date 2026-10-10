#!/bin/bash
# Download model weights (~16 GB each) and benchmark data into $HF_HOME before the first
# GPU job, so jobs don't spend GPU time downloading. Run in an interactive job:
#   salloc --partition=day --cpus-per-task=4 --mem=16G --time=2:00:00
#   bash scripts/setup/download_models.sh            # DR-Tulu-8B and Qwen3-8B
#   MODELS="qwen3_4b" bash scripts/setup/download_models.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/common.sh
resolve_envs

for alias in ${MODELS:-drtulu qwen3}; do
  repo="${MODEL_REPO[$alias]}"
  path=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$repo'))")
  # The snapshot directory name is the commit hash; keep a record for the report.
  echo "$(date -Iseconds) $alias $repo $(basename "$path")" | tee -a "$MOT_DATA/model_revisions.txt"
done

# Benchmark data: ResearchQA from Hugging Face (via DR Tulu's loader), the other two from
# the pinned repos in third_party/.
python - <<'EOF'
from mot import env  # noqa: F401
from mot import benchmarks
for name in benchmarks.NAMES:
    print(name, len(benchmarks.get(name).load()), "items")
EOF
