#!/bin/bash
# CPU setup/testing only: no model server, dataset selection, search or judging.
#SBATCH --job-name=deepscholar-offline
#SBATCH --account=cpsc4880
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/deepscholar-offline-%j.log
set -euo pipefail
: "${DS_ROOT:?Set isolated baseline checkout}"
: "${DS_BOOTSTRAP_PY:?Set read-only Python 3.12 interpreter}"
[[ "$(basename "$DS_ROOT")" == cpsc4880proj-deepscholar-baseline ]]
cd "$DS_ROOT"
if [[ ! -d .bootstrap ]]; then "$DS_BOOTSTRAP_PY" -m venv .bootstrap; fi
.bootstrap/bin/python -m pip install uv==0.12.5
if [[ ! -d .venv ]]; then .bootstrap/bin/uv venv --python "$DS_BOOTSTRAP_PY" .venv; fi
.bootstrap/bin/uv pip sync --python .venv/bin/python \
  experiments/deepscholar_baseline/requirements-linux.lock
.bootstrap/bin/uv pip check --python .venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OPENAI_AGENTS_DISABLE_TRACING=1 DO_NOT_TRACK=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
.venv/bin/python -m pytest -q -c experiments/deepscholar_baseline/pytest.ini \
  experiments/deepscholar_baseline/tests \
  --junitxml="reports/deepscholar-baseline-integration/bouchet-offline-${SLURM_JOB_ID}.xml"
.venv/bin/python -m experiments.deepscholar_baseline.cli preflight \
  > "reports/deepscholar-baseline-integration/bouchet-preflight-${SLURM_JOB_ID}.json"
