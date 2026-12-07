"""Prepare frozen DeepScholar-Bench (63) and ResearchQA (dev 50, test_mini 776) manifests."""
import hashlib
import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

import pandas as pd

from experiments.deepscholar_quality.dsbench import QUERY_TEMPLATE, ensure_fixed_nuggets

ROOT = Path(__file__).resolve().parents[1]
DS_DATASET_DIR = Path(os.environ.get("DS_DATASET_DIR", ROOT / "third_party/deepscholar-bench/dataset"))
RQA_VALID_SRC = Path(os.environ.get("RQA_VALID_SRC", ROOT / "third_party/dr-tulu/agent/evaluation/research_qa_eval/data/valid.json"))
SCRATCH_ROOT = Path(os.environ.get("DS_SCRATCH_ROOT", ROOT / "data/qwen35-baselines-1m-v1"))

RQA_REVISION = "87cdd81df0c5ea96de293859233e8e64dac3d168"
RQA_TEST_URL = f"https://huggingface.co/datasets/realliyifei/ResearchQA/resolve/{RQA_REVISION}/test.json"
SUBSET_REVISION = "d4e311c0f57fa7eb8da0b93bc9280680c73caa5c"
RQA_SUBSET_URL = f"https://huggingface.co/datasets/rl-research/researchqa_official_subset_ids/resolve/{SUBSET_REVISION}/researchqa_official_subset_ids.json"


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        partial = dest.with_suffix(dest.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("xb") as stream:
            stream.write(response.read())
        json.loads(partial.read_text())
        partial.rename(dest)
    return dest


def build_dsbench(dataset_csv: Path) -> list[dict]:
    df = pd.read_csv(dataset_csv)
    items = []
    for row_index, row in df.iterrows():
        aid = str(row["arxiv_id"]).strip()
        cutoff = str(row["published_date"]).strip()[:10]
        title = str(row["title"]).strip()
        abstract = str(row["abstract"]).strip()
        blocked_urls = []
        for col in ("abs_url", "arxiv_link"):
            val = str(row.get(col, "")).strip()
            if val and val.lower() != "nan":
                blocked_urls.append(val)
        if not blocked_urls:
            blocked_urls.append(f"https://arxiv.org/abs/{aid}")
        items.append({
            "case_id": f"q{int(row_index):02d}",
            "request": {
                "example_id": aid,
                "benchmark": "deepscholar",
                "prompt": QUERY_TEMPLATE.format(cutoff_date=cutoff, abstract=abstract),
                "cutoff": cutoff,
                "row_index": int(row_index),
                "blocked_urls": blocked_urls,
                "blocked_titles": [title] if title else [],
            },
        })
    return items


def build_rqa_dev(valid_path: Path) -> list[dict]:
    rows = json.loads(valid_path.read_text(encoding="utf-8"))
    sampled = random.Random(0).sample(rows, 50)
    items = []
    for i, r in enumerate(sampled):
        eid = hashlib.md5(r["query"].encode()).hexdigest()
        items.append({
            "case_id": f"q{i:03d}",
            "request": {
                "example_id": eid,
                "benchmark": "researchqa",
                "prompt": r["query"],
                "original_id": r["id"],
            },
        })
    return items


def build_rqa_test_mini(test_path: Path, subset_ids_path: Path) -> list[dict]:
    rows = json.loads(test_path.read_text(encoding="utf-8"))
    official_ids = set(json.loads(subset_ids_path.read_text(encoding="utf-8")))
    filtered = [r for r in rows if r["id"] in official_ids]
    rng = random.Random(42)
    rng.shuffle(filtered)
    items = []
    for i, r in enumerate(filtered):
        eid = hashlib.md5(r["query"].encode()).hexdigest()
        items.append({
            "case_id": f"q{i:03d}",
            "request": {
                "example_id": eid,
                "benchmark": "researchqa",
                "prompt": r["query"],
                "original_id": r["id"],
            },
        })
    return items


def build_rqa_test_100(test_path: Path, subset_ids_path: Path, *, n: int = 100, seed: int = 42) -> list[dict]:
    """Build a deterministic stratified sample of `n` questions from test_mini_776."""
    from collections import defaultdict

    rows = json.loads(test_path.read_text(encoding="utf-8"))
    official_ids = set(json.loads(subset_ids_path.read_text(encoding="utf-8")))
    filtered = sorted((r for r in rows if r["id"] in official_ids), key=lambda r: str(r["id"]))
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for row in filtered:
        by_domain[str(row.get("general_domain") or "unknown")].append(row)

    total = len(filtered)
    exact = {dom: (len(dom_rows) * n) / total for dom, dom_rows in by_domain.items()}
    counts = {dom: int(val) for dom, val in exact.items()}
    remainder = n - sum(counts.values())
    for dom, _ in sorted(exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))[:remainder]:
        counts[dom] += 1

    rng = random.Random(seed)
    sampled = []
    for dom in sorted(by_domain):
        sampled.extend(rng.sample(by_domain[dom], counts[dom]))
    rng.shuffle(sampled)

    items = []
    for i, r in enumerate(sampled):
        eid = hashlib.md5(r["query"].encode()).hexdigest()
        items.append({
            "case_id": f"q{i:03d}",
            "request": {
                "example_id": eid,
                "benchmark": "researchqa",
                "prompt": r["query"],
                "original_id": r["id"],
            },
        })
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=False)
    parser.add_argument("--rqa-test-100-only", action="store_true")
    parser.add_argument("--datasets-dir", type=Path, default=SCRATCH_ROOT / "datasets")
    args = parser.parse_args()
    if args.rqa_test_100_only:
        from collections import Counter

        datasets_dir = args.datasets_dir
        eval_dir = datasets_dir / "eval_only"
        test_json = eval_dir / "test.json"
        subset_json = eval_dir / "researchqa_official_subset_ids.json"
        items = build_rqa_test_100(test_json, subset_json)
        assert len(items) == 100
        out_path = datasets_dir / "researchqa_test_100.json"
        with out_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(items, indent=2) + "\n")
        by_id = {r["id"]: r for r in json.loads(test_json.read_text(encoding="utf-8"))}
        domains = Counter(by_id[it["request"]["original_id"]].get("general_domain") for it in items)
        print(json.dumps({
            "path": str(out_path),
            "count": len(items),
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "general_domain_counts": dict(domains),
        }, indent=2))
        return
    if args.root is None:
        parser.error("--root is required unless --rqa-test-100-only is set")
    datasets_dir = SCRATCH_ROOT / "datasets"
    eval_dir = datasets_dir / "eval_only"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.chmod(0o700)

    test_json = _download_if_missing(RQA_TEST_URL, eval_dir / "test.json")
    subset_json = _download_if_missing(RQA_SUBSET_URL, eval_dir / "researchqa_official_subset_ids.json")
    valid_copy = eval_dir / "valid.json"
    if not valid_copy.exists():
        valid_copy.write_bytes(RQA_VALID_SRC.read_bytes())

    dsbench_items = build_dsbench(DS_DATASET_DIR / "papers_with_related_works.csv")
    rqa_dev_items = build_rqa_dev(valid_copy)
    rqa_test_items = build_rqa_test_mini(test_json, subset_json)

    assert (len(dsbench_items), len(rqa_dev_items), len(rqa_test_items)) == (63, 50, 776)
    assert not ({x["request"]["original_id"] for x in rqa_dev_items} &
                {x["request"]["original_id"] for x in rqa_test_items})
    fixed = ensure_fixed_nuggets(DS_DATASET_DIR, eval_dir / "dsbench_nuggets_fixed")
    assert len(list(fixed.glob("*/res.json"))) == 63
    for items in (dsbench_items, rqa_dev_items, rqa_test_items):
        assert len({x["case_id"] for x in items}) == len(items)
        assert all(set(x["request"]) <= {
            "example_id", "benchmark", "prompt", "cutoff", "row_index", "blocked_urls",
            "blocked_titles", "original_id"} for x in items)
    for name, items in (
        ("dsbench_63.json", dsbench_items),
        ("researchqa_dev_50.json", rqa_dev_items),
        ("researchqa_test_mini_776.json", rqa_test_items),
    ):
        with (datasets_dir / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(items, indent=2) + "\n")

    from experiments.deepscholar_baseline.launch import code_manifest
    from scripts.run_qwen35_case import verify_release
    root = args.root
    previous = json.loads((root / "releases/qwen35-pilot-v1-inputs/manifest.json").read_text())
    pinned_files = [
        "scripts/prepare_qwen35_benchmarks.py", "scripts/run_baseline_shard.py",
        "scripts/baseline_release.py", "scripts/queue_baselines.py", "scripts/baseline_gate.py",
        "scripts/score_researchqa_batch.py", "scripts/slurm/qwen35_baseline_shard.sbatch",
        "scripts/slurm/score_baseline_judge.sbatch", "scripts/slurm/baseline_gate.sbatch",
        "scripts/slurm/qwen35_build_env.sh", "scripts/run_qwen35_case.py",
        "configs/deepscholar_baseline/qwen35_deepscholar.yaml",
        "experiments/deepscholar_quality/dsbench.py",
        "experiments/deepscholar_quality/judge_resilience.py",
        "experiments/deepscholar_quality/phi4.py", "mot/scorer_shims/sitecustomize.py",
    ]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    dataset_hashes = {str(p): digest(p) for p in datasets_dir.glob("*.json")}
    dataset_hashes.update({str(p): digest(p) for p in eval_dir.glob("*.json")})
    ds_repo = DS_DATASET_DIR.parent
    ds_files = list((ds_repo / "eval").rglob("*.py")) + list(DS_DATASET_DIR.rglob("*.json"))
    ds_files += list(DS_DATASET_DIR.glob("*.csv"))
    dataset_hashes.update({str(p): digest(p) for p in ds_files})
    release = {
        "suite": "qwen35-baselines-1m-v1", "output_root": str(SCRATCH_ROOT),
        "model_snapshot": previous["model_snapshot"], "kernel_preflight": previous["kernel_preflight"],
        "orchestration_sha256": {**code_manifest(root), **{n: digest(root/n) for n in pinned_files}},
        "artifact_sha256": dataset_hashes,
        "limits": {"total_model_tokens": 1000000, "synthesis_reserve_tokens": 25000,
                   "context_tokens": 40960, "output_tokens": 4096},
        "architecture": "deepscholar", "reasoning": "disabled",
        "scope": "full fixed baseline suite; no rubric-conditioned generation or test-set tuning",
        "dataset_revisions": {"ResearchQA": RQA_REVISION, "official_subset_ids": SUBSET_REVISION},
        "phases": [
            {"name": "researchqa_dev_50", "benchmark": "researchqa", "count": 50,
             "manifest": str(datasets_dir/"researchqa_dev_50.json"), "rubric": str(valid_copy),
             "walltime": "04:00:00"},
            {"name": "dsbench_63", "benchmark": "dsbench", "count": 63,
             "manifest": str(datasets_dir/"dsbench_63.json"), "walltime": "08:00:00"},
            {"name": "researchqa_test_mini_776", "benchmark": "researchqa", "count": 776,
             "manifest": str(datasets_dir/"researchqa_test_mini_776.json"), "rubric": str(test_json),
             "walltime": "24:00:00"},
        ],
        "failure_policy": "stop new generation on first failure; never delete or retry partial/failed runs; score completed reports; gate subsequent phases on complete generation and scoring",
        "judges": ["AtlaAI/Selene-1-Mini-Llama-3.1-8B", "mistralai/Mistral-Small-24B-Instruct-2501"],
        "judge_scope": "open-weight substitutions, not published-judge reproduction",
        "max_concurrent_generation_instances": 2, "gpus_per_instance": 4,
    }
    verify_release(root, release)
    with (SCRATCH_ROOT/"release.json").open("x") as stream:
        stream.write(json.dumps(release, indent=2) + "\n")

    summary = {
        "dsbench_63": len(dsbench_items),
        "researchqa_dev_50": len(rqa_dev_items),
        "researchqa_test_mini": len(rqa_test_items),
        "datasets_dir": str(datasets_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
