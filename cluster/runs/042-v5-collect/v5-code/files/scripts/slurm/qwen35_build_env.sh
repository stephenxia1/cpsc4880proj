# Shared build environment for CPU precompilation and H200 inference.
module load CUDA/12.8.0
BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
export PATH="$BIN:$PATH"
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
command -v nvcc
command -v ninja
command -v c++
nvcc --version
ninja --version
export MAX_JOBS=4
export FLASHINFER_CUDA_ARCH_LIST=9.0a
export FLASHINFER_WORKSPACE_BASE=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/build
export CUDA_CACHE_PATH="$FLASHINFER_WORKSPACE_BASE/cuda-cache"
export TORCHINDUCTOR_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/inductor-${SLURM_JOB_ID:-local}"
export PYTHONPATH="$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
export OPENAI_AGENTS_DISABLE_TRACING=1 LITELLM_LOCAL_MODEL_COST_MAP=True
