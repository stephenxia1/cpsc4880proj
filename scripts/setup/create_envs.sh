#!/bin/bash
# One-time setup on Bouchet: pinned upstream code and three conda environments.
# YCRC asks that environments be built on a compute node, not the login node:
#   salloc --partition=day --cpus-per-task=8 --mem=32G --time=3:00:00
#   bash scripts/setup/create_envs.sh
set -eo pipefail  # no -u: conda's activate scripts reference unset variables
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/common.sh
conda_init
mkdir -p logs "$MOT_DATA" "$HF_HOME" "$MOT_CACHE_DIR" "$MOT_RESULTS_DIR"

bash scripts/setup/fetch_third_party.sh

have_env() { conda env list | awk '{print $1}' | grep -qx "$1"; }

# 1. vLLM (serves DR-Tulu-8B and Qwen3-8B). The wheel bundles its own CUDA runtime.
# v0.19.1 is the release YCRC's own vLLM recipe uses; if pip cannot install it, follow
# their source build: https://docs.ycrc.yale.edu/ai/pythonpackages/
have_env "$MOT_VLLM_ENV" || conda create -y -n "$MOT_VLLM_ENV" python=3.12
conda activate "$MOT_VLLM_ENV"
pip install --upgrade pip
pip install "${VLLM_SPEC:-vllm==0.19.1}"
python -c "import vllm; print('vllm', vllm.__version__)"

# 2. Our code, DR Tulu's agent library and the ResearchQA / DRB II scorers.
have_env "$MOT_ENV" || conda create -y -n "$MOT_ENV" python=3.10
conda activate "$MOT_ENV"
pip install --upgrade pip
# Versions validated by our tests on Linux; dr_agent itself leaves most of them unpinned.
pip install -c scripts/setup/mot-env.constraints.txt \
  -e "$MOT_THIRD_PARTY/dr-tulu/agent" -e ".[dev]" python-docx   # python-docx: DRB II's scorer
python -c "import litellm, dr_agent, mot; print('mot env imports OK')"
# crawl4ai (our free page fetcher) drives a headless Chromium.
python -m playwright install chromium
(cd "$MOT_THIRD_PARTY/dr-tulu/agent" && python scripts/evaluate.py --help >/dev/null) \
  && echo "dr-tulu scorer imports OK"

# 3. DeepScholar-Bench's eval (LOTUS, nuggetizer). Its requirements use repo-relative paths.
have_env "$MOT_DEEPSCHOLAR_ENV" || conda create -y -n "$MOT_DEEPSCHOLAR_ENV" python=3.10
conda activate "$MOT_DEEPSCHOLAR_ENV"
pip install --upgrade pip
# Current pip rejects its "git+...#egg=lotus_ai[extras]" line; rewrite it as "name[extras] @ url".
(cd "$MOT_THIRD_PARTY/deepscholar-bench" \
  && sed -E 's|^git\+(https://[^#]+)#egg=([A-Za-z0-9_.-]+)(\[[^]]*\])?$|\2\3 @ git+\1|' requirements.txt > /tmp/deepscholar-requirements.$$.txt \
  && pip install -r /tmp/deepscholar-requirements.$$.txt)
python -c "import nltk; nltk.download('punkt_tab')"   # the eval needs it but never downloads it

echo "Environments ready: $MOT_VLLM_ENV, $MOT_ENV, $MOT_DEEPSCHOLAR_ENV"
