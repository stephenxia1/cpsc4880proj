"""Two parallel model instances, no retries; judge all completed real reports."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil

from scripts import run_small_v1 as shared


def main():
    root = shared.ROOT
    manifest = json.loads(shared.MANIFEST.read_text())
    assert manifest["arms"] == ["deepscholar", "planner_tools"]
    for name, digest in manifest["orchestration_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    from experiments.deepscholar_baseline.launch import check
    for case in shared.CASES:
        for arm in shared.ARMS:
            check(root / f"releases/{shared.PREFIX}-{case['case']}-{arm}")
    compat = json.loads((root / "results/qwen35-compat-build-v1/summary.json").read_text())
    assert compat["status"] == "completed" and all(
        compat["pipelines"][a]["status"] == "completed" for a in shared.ARMS)
    shared.QUALITY.mkdir(exist_ok=False)
    shutil.copy2(shared.MANIFEST, shared.QUALITY / "manifest.json")
    env = dict(os.environ, DS_AUTHORIZE_LIVE="yes", DS_AUTHORIZE_JUDGE="yes")
    env["DS_RUN_MANIFEST"] = str(shared.MANIFEST)
    with (root / f"results/{shared.PREFIX}-submission.txt").open("x", buffering=1) as journal:
        def generation(arm):
            # Separate job log handles avoid interleaving writes from the threads.
            with (root / f"results/{shared.PREFIX}-{arm}-submission.txt").open("x", buffering=1) as log:
                return shared.submit("scripts/slurm/qwen35_comparison.sbatch",
                                     shared.PREFIX + "-" + arm, dict(env, DS_ARM=arm), log)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {arm: pool.submit(generation, arm) for arm in shared.ARMS}
            for arm, future in futures.items():
                journal.write(f"{arm}: success={future.result()}\n")
        env["DS_VLLM_BIN"] = "/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin"
        for case in shared.CASES:
            completed = {}
            for arm in shared.ARMS:
                run = root / f"results/{shared.PREFIX}-{case['case']}-{arm}-r0"
                if (run / "outcome.json").exists() and json.loads((run / "outcome.json").read_text())["status"] == "completed":
                    completed[arm] = run
            if not completed:
                continue
            quality_root = shared.prepare(case, completed)
            env.update(DS_QUALITY_ROOT=str(quality_root), NLTK_DATA=str(quality_root / "nltk_data"),
                       DS_QUALITY_ARMS=" ".join(completed))
            for judge, model in (("llama", "AtlaAI/Selene-1-Mini-Llama-3.1-8B"),
                                 ("mistral", "mistralai/Mistral-Small-24B-Instruct-2501")):
                env.update(DS_JUDGE_MODEL=model, DS_QUALITY_OUTPUT=str(quality_root / ("score-" + judge)))
                shared.submit("scripts/slurm/deepscholar_quality.sbatch",
                              f"{shared.PREFIX}-{case['case']}-{judge}", env, journal)
    shared.analyze()


if __name__ == "__main__":
    main()
