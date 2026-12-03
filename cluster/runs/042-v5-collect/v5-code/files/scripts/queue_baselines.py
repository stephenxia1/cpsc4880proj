"""Queue fixed baseline phases with success gates; never resubmit automatically."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--after-generation", nargs="+", type=int, default=[])
    args = parser.parse_args()
    release = json.loads(args.release.read_text())
    suite_root = Path(release["output_root"])
    base = dict(os.environ, DS_SUITE_RELEASE=str(args.release),
                DS_SUITE_SHA256=hashlib.sha256(args.release.read_bytes()).hexdigest(),
                DS_SUITE_ROOT=str(suite_root), DS_AUTHORIZE_LIVE="yes")
    from scripts.run_qwen35_case import verify_release
    from scripts.baseline_release import released_arm
    verify_release(Path(base["DS_ROOT"]), release)
    arm = released_arm(release)
    config_arm = "planner_tools" if arm in {"planner_search_hop", "planner_search_read",
                                          "planner_augmented_hop"} else arm
    if arm in {"postfilter_hop", "facet_mot", "facet_mot_outline", "facet_mot_v2", "facet_mot_v3", "facet_mot_v4", "facet_mot_v4_no_outline", "facet_mot_v5", "simple"}:
        config_arm = "deepscholar"
    job_prefix = "" if arm == "deepscholar" else "tools-"
    journal = suite_root / "submission.jsonl"
    all_jobs = []
    with journal.open("x", buffering=1) as log:
        def submit(script, env, name, dependencies=None, mode="afterok", walltime=None, begin=None):
            cmd = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", "--job-name=" + job_prefix + name]
            if dependencies:
                cmd += ["--dependency=" + mode + ":" + ":".join(dependencies)]
            if walltime:
                cmd += ["--time=" + walltime]
            if begin:
                cmd += ["--begin=" + begin]
            cmd.append(script)
            result = subprocess.run(cmd, cwd=base["DS_ROOT"], env=env,
                                    capture_output=True, text=True, check=True)
            job = result.stdout.strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Unexpected Slurm response")
            row = {"job_id": job, "name": job_prefix + name, "dependencies": dependencies, "mode": mode}
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            all_jobs.append(job)
            return job
        prior = [str(job) for job in args.after_generation]
        generation_dependency_mode = "afterany" if prior else "afterok"
        for phase in release["phases"]:
            out = suite_root / phase["name"]
            out.mkdir(exist_ok=False)
            for item in release.get("carry_over", []):
                if item["phase"] == phase["name"]:
                    source = Path(item["source"])
                    outcome = source / "outcome.json"
                    if (hashlib.sha256(outcome.read_bytes()).hexdigest() != item["outcome_sha256"]
                            or json.loads(outcome.read_text()).get("architecture") != arm):
                        raise ValueError("Carry-over outcome does not match released arm")
                    dest = out / "runs" / arm / item["case_id"]
                    shutil.copytree(source, dest)
            env = dict(base, DS_PHASE=phase["name"], DS_MANIFEST=phase["manifest"],
                       DS_OUTPUT_ROOT=str(out), DS_BENCHMARK=phase["benchmark"],
                       DS_CONFIG=base["DS_ROOT"] + f"/configs/deepscholar_baseline/qwen35_{config_arm}.yaml",
                       DS_ARM=arm,
                       DS_SEARCH_BACKEND=phase.get("search_backend", "arxiv"),
                       DS_COUNT=str(phase["count"]), DS_MAX_TOKENS="1000000")
            if phase.get("rubric"):
                env["DS_RUBRIC_FILE"] = phase["rubric"]
            if "retry_rows" in phase:
                env["DS_SCORE_ROWS"] = " ".join(map(str, phase["retry_rows"]))
            middle = (phase["count"] + 1) // 2
            ranges = phase.get("generation_ranges", ((0, middle), (middle, phase["count"])))
            generation = [
                submit("scripts/slurm/qwen35_baseline_shard.sbatch",
                       dict(env, DS_START=str(start), DS_END=str(end)),
                        f"base-{phase['name']}-s{i}", prior, mode=generation_dependency_mode,
                        walltime=phase["walltime"],
                       begin=phase.get("generation_not_before"))
                for i, (start, end) in enumerate(ranges)
            ]
            judges = [
                submit("scripts/slurm/score_baseline_judge.sbatch",
                       dict(env, DS_JUDGE_MODEL=model, DS_SCORE_OUTPUT=str(out / ("score-" + tag))),
                       f"judge-{phase['name']}-{tag}", generation, mode="afterany")
                for tag, model in (("llama", "AtlaAI/Selene-1-Mini-Llama-3.1-8B"),
                                   ("mistral", "mistralai/Mistral-Small-24B-Instruct-2501"))
            ]
            if "retry_rows" in phase:
                prior = judges  # Full-suite gate is run after merging the targeted scores.
            else:
                prior = [submit("scripts/slurm/baseline_gate.sbatch", env,
                                 f"gate-{phase['name']}", generation + judges, mode="afterany")]
            generation_dependency_mode = "afterok"
    (suite_root / "all-job-ids.json").write_text(json.dumps(all_jobs) + "\n")


if __name__ == "__main__":
    main()
