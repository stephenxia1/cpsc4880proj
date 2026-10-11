"""Score finished runs with each benchmark's official scorer: python -m mot.score results/<run_id> [...]

Needs only API access (judges), not GPUs, so run it in a CPU job (scripts/slurm/score.sbatch).
Writes results/<run_id>/scores/summary.json.
"""

from . import env  # noqa: F401

import argparse
import json
import os
import time
from pathlib import Path

from . import benchmarks


def score(run_dir: Path, retry_failed: bool = False) -> dict:
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    bench = benchmarks.get(manifest["benchmark"])
    metrics = bench.score(run_dir, retry_failed=retry_failed)
    summary = {"run_id": manifest["run_id"], "benchmark": manifest["benchmark"], "scored": time.strftime("%Y-%m-%dT%H:%M:%S"), **metrics}
    (run_dir / "scores").mkdir(exist_ok=True)
    # An open-model dev judge (score_local_judge.sbatch) never overwrites an official score.
    name = "summary_local.json" if os.environ.get("MOT_JUDGE_BASE_URL") else "summary.json"
    (run_dir / "scores" / name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--retry-failed", action="store_true", help="DRB II: re-judge only tasks whose judging failed")
    args = p.parse_args()
    for run_dir in args.run_dirs:
        score(run_dir, retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
