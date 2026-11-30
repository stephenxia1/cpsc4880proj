#!/bin/bash
#SBATCH --job-name=baseline-stage-gate
#SBATCH --account=cpsc4880
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${DS_ROOT:?}"
export PYTHONPATH="$DS_ROOT"
"$DS_ROOT/.venv/bin/python" scripts/baseline_gate.py
