#!/bin/bash
# Prepared only. Submit one explicitly selected arm after live-run approval.
#SBATCH --job-name=deepscholar-matched
#SBATCH --account=cpsc4880
#SBATCH --partition=gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --constraint=gpu:rtx_pro_6000_blackwell
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=logs/deepscholar-matched-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_BUNDLE:?}"
cd "$DS_ROOT"
"$DS_ROOT/.venv/bin/python" - "$DS_BUNDLE" <<'PY'
from pathlib import Path
import sys
from experiments.deepscholar_baseline.launch import check, load_limits
from experiments.deepscholar_baseline.budget import MatchedLimits
p = Path(sys.argv[1])
check(p)
assert isinstance(load_limits(p / "limits.yaml"), MatchedLimits)
PY
# Reuse the audited provider check, cached server, sampler and live gate.
bash "$DS_ROOT/scripts/slurm/deepscholar_profile.sbatch"
