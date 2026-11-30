#!/bin/bash
#SBATCH --job-name=qwen35-download
#SBATCH --account=cpsc4880
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/qwen35-download-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_COMPAT_RELEASE:?}"
cd "$DS_ROOT"
export PYTHONPATH="$DS_ROOT"
export HF_HOME=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-research/hf
export HF_XET_CACHE="$HF_HOME/xet"
export DS_DOWNLOAD_ONLY=yes
/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin/python \
  -u scripts/prepare_qwen35_compat.py
