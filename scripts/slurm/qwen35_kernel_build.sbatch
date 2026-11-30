#!/bin/bash -l
#SBATCH --job-name=qwen35-kernel-build
#SBATCH --account=cpsc4880
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/qwen35-kernel-build-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_COMPAT_OUTPUT:?}" "${DS_COMPAT_RELEASE:?}"
cd "$DS_ROOT"
source scripts/slurm/qwen35_build_env.sh
"$BIN/python" scripts/qwen35_kernel_check.py build
