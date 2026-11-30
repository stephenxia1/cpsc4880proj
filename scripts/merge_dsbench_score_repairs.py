"""Merge saved 63-paper scoring repairs without changing original summaries."""
import json
from pathlib import Path
from statistics import mean


ROOT = Path("results")
ARMS = {
    "deepscholar": ("qwen35-baselines-1m-v8-dsbench", "stage-summary-repaired.json"),
    "planner_tools": ("qwen35-planner-tools-1m-dsbench-v2", "stage-summary.json"),
    "planner_search_hop": ("full-hop", "stage-summary.json"),
    "planner_search_read": ("full-read", "stage-summary-repaired.json"),
}


def load(suite, filename):
    return json.loads((ROOT / f"{suite}-monitor" / "dsbench_63" / filename).read_text())


def main():
    stages = {arm: load(*source) for arm, source in ARMS.items()}
    importance = load("hop-importance-repair-v2", "score-importance/summary.json")
    assert importance["status"] == "completed"
    recovered = importance["arms"]["planner_search_hop"]["per_question"]
    assert len(recovered) == 27
    nuggets = {}
    for judge in ("llama", "mistral"):
        try:
            nug = load("nugget-repair", f"score-{judge}/summary.json")
        except FileNotFoundError:
            continue
        if nug["status"] in {"completed", "completed_with_failures"}:
            nuggets[judge] = nug

    control = stages["planner_tools"]
    row = next(r for r in control["generation"] if r["case_id"] == "q06")
    assert row["provider_interruption"] and row["tokens"] == 740
    control["superseded_generation_attempts"] = [dict(row)]
    row.update(status="completed", error=None, source_count=22, narrative_artifact="intro.md",
               provider_interruption=False, tokens=320330)
    control["n_completed"] += 1
    control["n_provider_interruptions"] -= 1
    control["total_generation_tokens"] += 320330 - 740
    control["superseded_generation_tokens"] = 740
    control["status"] = "completed"

    for arm, stage in stages.items():
        generation = {str(int(r["case_id"][1:])): r for r in stage["generation"]}
        assert sum(r["status"] == "completed" for r in generation.values()) == stage["n_completed"]
        for judge, score in stage["scores"].items():
            summary = score["arms"][arm]
            cells = summary["per_question"]
            assert set(cells) == set(generation) and len(cells) == 63
            if arm == "planner_tools":
                repair = load("control-q06-score", f"score-{judge}/summary.json")
                assert repair["status"] == "completed" and repair["model"] == score["model"]
                cells["6"] = repair["arms"][arm]["per_question"]["6"]
                summary["n_parsed"] += 1
            if arm == "planner_search_hop":
                for q, metrics in recovered.items():
                    assert cells[q]["document_importance"]["error_type"] == "EvaluationFailure"
                    cell = metrics["document_importance"]
                    assert cell["status"] == "completed"
                    cells[q]["document_importance"] = cell
            if judge in nuggets:
                nug = nuggets[judge]
                assert nug["model"] == score["model"]
                new = nug["arms"][arm]["per_question"]
                assert set(new) == set(cells)
            for q, ms in cells.items():
                if judge in nuggets:
                    ms["nugget_coverage"] = new[q]["nugget_coverage"]
                elif ms["nugget_coverage"]["status"] == "completed":
                    ms["nugget_coverage"] = {
                        "status": "pending", "value": None, "error_type": "invalid_original_run"
                    }
            score["per_metric_all_zero_for_expected_failures"] = {}
            for m in score["metrics"]:
                vals = [ms[m]["value"] for ms in cells.values() if ms[m]["status"] == "completed"]
                failed = sum(ms[m]["status"] == "failed" for ms in cells.values())
                pending = 63 - len(vals) - failed
                valid = mean(vals) if vals else None
                full = valid if len(vals) == 63 else None
                summary["metric_counts"][m] = dict(
                    completed_count=len(vals), failed_count=failed, pending_count=pending,
                    mean_valid=valid, mean_all_questions=full,
                )
                summary["per_metric"][m] = full
                summary["per_metric_valid_mean"][m] = valid
                if all(ms[m]["status"] == "completed" or (
                    ms[m].get("error_type") == "missing_report" and generation[q].get("expected_failure")
                ) for q, ms in cells.items()):
                    score["per_metric_all_zero_for_expected_failures"][m] = sum(vals) / 63
            score["status"] = "completed_with_failures" if judge in nuggets else "pending_nugget_repair"

    out = ROOT / "dsbench-scoring-merged"
    out.mkdir(exist_ok=True)
    name = "final" if len(nuggets) == 2 else "preliminary"
    path = out / f"{name}.json"
    artifact = {"nugget_repair_judges": sorted(nuggets), "stages": stages}
    if path.exists():
        assert json.loads(path.read_text()) == artifact, f"Preserve existing {path}"
    else:
        with path.open("x") as f:
            json.dump(artifact, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
