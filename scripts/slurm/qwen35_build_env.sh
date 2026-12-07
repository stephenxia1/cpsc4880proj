# Shared build environment for CPU precompilation and H200 inference.
module load CUDA/12.8.0
BIN="${VLLM_BIN:-${CONDA_PREFIX:-}/bin}"
if [[ -n "$BIN" && -d "$BIN" ]]; then export PATH="$BIN:$PATH"; fi
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
command -v nvcc
command -v ninja
command -v c++
nvcc --version
ninja --version
export MAX_JOBS=4
export FLASHINFER_CUDA_ARCH_LIST=9.0a
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${DS_SCRATCH_ROOT:-/tmp}/qwen35-research/build}"
export CUDA_CACHE_PATH="$FLASHINFER_WORKSPACE_BASE/cuda-cache"
export TORCHINDUCTOR_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/inductor-${SLURM_JOB_ID:-local}"
export PYTHONPATH="$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
export OPENAI_AGENTS_DISABLE_TRACING=1 LITELLM_LOCAL_MODEL_COST_MAP=True
