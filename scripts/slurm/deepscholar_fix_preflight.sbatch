#!/bin/bash
# CPU-only verification of fixed runtime; no live HTTP or model calls.
#SBATCH --job-name=deepscholar-fix-tests
#SBATCH --account=cpsc4880
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/deepscholar-fix-tests-%j.log
set -euo pipefail
: "${DS_ROOT:?}" "${DS_BUNDLE:?}"
[[ "$(basename "$DS_ROOT")" == cpsc4880proj-deepscholar-baseline ]]
cd "$DS_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OPENAI_AGENTS_DISABLE_TRACING=1 DO_NOT_TRACK=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
.venv/bin/python -m experiments.deepscholar_baseline.launch check --bundle "$DS_BUNDLE"
.venv/bin/python -m pytest -q -c experiments/deepscholar_baseline/pytest.ini \
  experiments/deepscholar_baseline/tests \
  --junitxml="results/provider-fix-tests-bouchet-${SLURM_JOB_ID}.xml"
.venv/bin/python -m experiments.deepscholar_baseline.launch check --bundle "$DS_BUNDLE"
