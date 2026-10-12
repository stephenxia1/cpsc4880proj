#!/bin/bash
# Settings shared by the setup and job scripts. Source from the repo root:
#   source scripts/common.sh
# Override anything by exporting it first, or in scripts/local.sh (gitignored), e.g.
#   export MOT_DATA=/nfs/roberts/project/<course>/<netid>/cpsc4880

MOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MOT_ROOT
if [ -f "$MOT_ROOT/scripts/local.sh" ]; then source "$MOT_ROOT/scripts/local.sh"; fi

# Large files live outside the repo: model weights (~16 GB per 8B model), API caches and
# results. Use project space, not scratch: Bouchet purges scratch files after 30 days.
# Course accounts are deleted a month after exams end, so copy results out before then.
: "${MOT_DATA:=$HOME/project/cpsc4880}"
export MOT_DATA
export HF_HOME="${HF_HOME:-$MOT_DATA/hf}"
export MOT_CACHE_DIR="${MOT_CACHE_DIR:-$MOT_DATA/cache}"
export MCP_CACHE_DIR="${MCP_CACHE_DIR:-$MOT_CACHE_DIR/mcp}"
export MOT_RESULTS_DIR="${MOT_RESULTS_DIR:-$MOT_DATA/results}"
export MOT_THIRD_PARTY="${MOT_THIRD_PARTY:-$MOT_ROOT/third_party}"

# Conda environments built by scripts/setup/create_envs.sh
: "${MOT_ENV:=mot}"                         # our code, dr_agent, ResearchQA and DRB II scorers
: "${MOT_VLLM_ENV:=mot-vllm}"               # vLLM only, so its torch pins stay separate
: "${MOT_DEEPSCHOLAR_ENV:=mot-deepscholar}" # DeepScholar-Bench's eval (LOTUS)

# Model aliases used in configs/systems (see mot/endpoints.py) -> Hugging Face repos
declare -A MODEL_REPO=(
  [drtulu]="rl-research/DR-Tulu-8B"
  [qwen3]="Qwen/Qwen3-8B"
  [qwen3_4b]="Qwen/Qwen3-4B"
  [phi4]="microsoft/phi-4"          # second dev judge only (16k context: MOT_MAX_MODEL_LEN=16384)
)

# API keys for child processes (python also reads .env itself)
if [ -f "$MOT_ROOT/.env" ]; then
  set -a; source "$MOT_ROOT/.env"; set +a
fi

# module and conda's activate scripts reference unset variables, so both helpers turn off
# `set -u` while they run and restore it afterwards.
conda_init() {
  local had_u=0; [[ $- == *u* ]] && had_u=1; set +u
  module reset >/dev/null 2>&1 || true
  module load miniconda
  eval "$(conda shell.bash hook)"
  (( had_u )) && set -u
  return 0
}

# Sets MOT_PY (mot env), VLLM_BIN (mot-vllm env's bin dir) and, when present,
# MOT_DEEPSCHOLAR_PYTHON. The mot env is left active. If MOT_PY and VLLM_BIN are already
# set (a virtualenv setup, or the job-script tests), conda is skipped.
resolve_envs() {
  if [ -n "${MOT_PY:-}" ] && [ -n "${VLLM_BIN:-}" ]; then
    return 0
  fi
  conda_init
  local had_u=0; [[ $- == *u* ]] && had_u=1; set +u
  if conda activate "$MOT_VLLM_ENV" 2>/dev/null; then
    VLLM_BIN="$(dirname "$(command -v python)")"
  fi
  if conda activate "$MOT_DEEPSCHOLAR_ENV" 2>/dev/null; then
    export MOT_DEEPSCHOLAR_PYTHON="$(command -v python)"
  fi
  conda activate "$MOT_ENV"
  MOT_PY="$(command -v python)"
  (( had_u )) && set -u
  return 0
}
