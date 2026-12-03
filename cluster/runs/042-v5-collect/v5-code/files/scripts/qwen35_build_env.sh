# Shared by CPU kernel prebuild and GPU inference; source after module initialization.
module load CUDA/12.8.0
export DS_VLLM_BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
export PATH="$DS_VLLM_BIN:$PATH"
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export MAX_JOBS=4
export FLASHINFER_CUDA_ARCH_LIST=9.0a
export FLASHINFER_WORKSPACE_BASE=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/flashinfer-build
export CUDA_CACHE_PATH=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/cuda-cache
export TORCHINDUCTOR_CACHE_DIR=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/inductor-cache
command -v nvcc ninja g++
nvcc --version
ninja --version
