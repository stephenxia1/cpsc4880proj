"""Authorized frozen three-question pilot; stop generation on failure, score successes."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(os.environ["DS_ROOT"])
PREFIX = os.environ.get("DS_RUN_PREFIX", "small-v1")
if not re.fullmatch(r"[A-Za-z0-9_-]+", PREFIX):
    raise ValueError("Run prefix must be a safe path component")
MANIFEST = ROOT / f"releases/{PREFIX}-inputs/manifest.json"
ARMS = json.loads(MANIFEST.read_text())["arms"]
CASES = json.loads(MANIFEST.read_text())["questions"]
BASE = ROOT / "quality/matched-300k-v3"
QUALITY = ROOT / "quality" / PREFIX


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def submit(script, name, env, journal):
    result = subprocess.run(
        ["sbatch", "--wait", "--parsable", "--job-name=" + name, script],
        cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(result.stdout, flush=True)
    journal.write(result.stdout + f"\n{name}: exit={result.returncode}\n")
    journal.flush()
    return result.returncode == 0


def prepare(case, completed):
    """Only called after generation; no rubric text is exposed to generation."""
    root = QUALITY / case["case"]
    root.mkdir()
    source_vendor = BASE / "vendor/dr-tulu/agent/evaluation/research_qa_eval"
    vendor = root / "vendor/dr-tulu/agent/evaluation/research_qa_eval"
    shutil.copytree(source_vendor, vendor, ignore=shutil.ignore_patterns("data", "__pycache__"))
    (vendor / "data").mkdir()
    dataset = ROOT / "quality/small-v1-eval-only.json"
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("evaluation_dataset_sha256") and (
        hashlib.sha256(dataset.read_bytes()).hexdigest() != manifest["evaluation_dataset_sha256"]
    ):
        raise ValueError("Evaluation dataset differs from the preselected release")
    rows = json.loads(dataset.read_text())
    row = next(r for r in rows if r["id"] == case["original_id"])
    assert row["query"] == case["question"]
    write(vendor / "data/valid.json", [row])
    for name in ("dependencies", "nltk_data"):
        (root / name).symlink_to(BASE / name, target_is_directory=True)
    for name in ("AtlaAI__Selene-1-Mini-Llama-3.1-8B", "mistralai__Mistral-Small-24B-Instruct-2501"):
        shutil.copy2(BASE / (name + ".model.json"), root / (name + ".model.json"))
    from experiments.deepscholar_baseline.exports import export
    status = json.loads((BASE / "quality-status.json").read_text())
    status.update(
        original_id=case["original_id"], scope="Preselected three-question development pilot",
        arms={}, rubric_items=len(row["rubric"]), status="prepared_for_local_judges",
        quality_scores_available=False,
    )
    for name in ("compute_coverage.py", "researchqa_loader.py", "data/valid.json"):
        status["scorer_sha256"][name] = hashlib.sha256((vendor / name).read_bytes()).hexdigest()
    for arm, run in completed.items():
        export(run, root / arm)
        answer = json.loads((root / arm / "outputs.jsonl").read_text())["final_response"]
        status["arms"][arm] = {"answer_sha256": hashlib.sha256(answer.encode()).hexdigest()}
    write(root / "quality-status.json", status)
    return root


def analyze():
    records = []
    for case in CASES:
        for arm in ARMS:
            run = ROOT / f"results/{PREFIX}-{case['case']}-{arm}-r0"
            row = {"case": case["case"], "arm": arm, "status": "not_submitted"}
            if (run / "outcome.json").exists():
                outcome = json.loads((run / "outcome.json").read_text())
                row.update(status=outcome["status"], error=outcome.get("error"))
                if (run / "resources.json").exists():
                    resources = json.loads((run / "resources.json").read_text())
                    row["tokens"] = resources["reported_tokens"]
                if (run / "profile-metrics.json").exists():
                    metrics = json.loads((run / "profile-metrics.json").read_text())
                    row["actions"] = metrics.get("comparison_audit", [])
                if outcome["status"] == "completed":
                    row.update(sources=outcome["source_count"],
                               words=len((run / "intro.md").read_text().split()))
            row["scores"] = {}
            for judge in ("llama", "mistral"):
                summary = QUALITY / case["case"] / ("score-" + judge) / "summary.json"
                if summary.exists():
                    s = json.loads(summary.read_text())
                    if arm in s.get("arms", {}):
                        row["scores"][judge] = s["arms"][arm]["coverage_percent"]
            records.append(row)
    aggregates = {}
    for judge in ("llama", "mistral"):
        common = [c["case"] for c in CASES if all(
            any(r["case"] == c["case"] and r["arm"] == arm and judge in r["scores"]
                for r in records) for arm in ARMS)]
        aggregates[judge] = {
            "complete_all_arm_cases": common,
            "mean_coverage": {arm: sum(r["scores"][judge] for r in records
                if r["case"] in common and r["arm"] == arm) / len(common)
                for arm in ARMS} if common else {},
        }
    result = {"records": records, "paired_complete_case_aggregates": aggregates,
              "caveat": "Three development questions, one generation per arm; rubric coverage is not factual or citation-support accuracy."}
    write(QUALITY / "analysis.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    os.chdir(ROOT)
    env = dict(os.environ)
    env.update(
        DS_AUTHORIZE_LIVE="yes", DS_AUTHORIZE_JUDGE="yes",
        DS_MODEL_SNAPSHOT="/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/cpsc4880/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218",
        DS_VLLM_BIN="/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin",
    )
    env["DS_TOKENIZER"] = env["DS_MODEL_SNAPSHOT"] + "/tokenizer.json"
    manifest = json.loads(MANIFEST.read_text())
    for name, expected in manifest.get("orchestration_sha256", {}).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen orchestration/scoring code changed: " + name)
    # Validate all frozen bundles before spending GPU resources.
    from experiments.deepscholar_baseline.launch import check
    for case in CASES:
        for arm in ARMS:
            check(ROOT / f"releases/{PREFIX}-{case['case']}-{arm}")
    QUALITY.mkdir(exist_ok=False)
    shutil.copy2(MANIFEST, QUALITY / "manifest.json")
    with (ROOT / f"results/{PREFIX}-submission.txt").open("x", buffering=1) as journal:
        failed = False
        for case in CASES:
            for arm in ARMS:
                name = f"{PREFIX}-{case['case']}-{arm}"
                env["DS_BUNDLE"] = str(ROOT / "releases" / name)
                env["DS_OUTPUT"] = str(ROOT / "results" / (name + "-r0"))
                ok = submit("scripts/slurm/deepscholar_comparison.sbatch", name, env, journal)
                outcome = Path(env["DS_OUTPUT"]) / "outcome.json"
                if not ok or not outcome.exists() or json.loads(outcome.read_text())["status"] != "completed":
                    journal.write("Stopping all generation after failure; no retries.\n")
                    failed = True
                    break
            if failed:
                break
        # Judge every successful report, including a partially completed question.
        for case in CASES:
            completed = {}
            for arm in ARMS:
                run = ROOT / f"results/{PREFIX}-{case['case']}-{arm}-r0"
                if (run / "outcome.json").exists() and json.loads((run / "outcome.json").read_text())["status"] == "completed":
                    completed[arm] = run
            if not completed:
                continue
            root = prepare(case, completed)
            env.update(DS_QUALITY_ROOT=str(root), NLTK_DATA=str(root / "nltk_data"),
                       DS_QUALITY_ARMS=" ".join(completed))
            for judge, model in (
                ("llama", "AtlaAI/Selene-1-Mini-Llama-3.1-8B"),
                ("mistral", "mistralai/Mistral-Small-24B-Instruct-2501"),
            ):
                env.update(DS_JUDGE_MODEL=model, DS_QUALITY_OUTPUT=str(root / ("score-" + judge)))
                submit("scripts/slurm/deepscholar_quality.sbatch",
                       f"{PREFIX}-{case['case']}-{judge}", env, journal)
    analyze()


if __name__ == "__main__":
    main()
