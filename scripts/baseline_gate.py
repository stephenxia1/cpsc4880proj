"""Report stage completion/cost and gate the next baseline phase."""
import json
import os
from pathlib import Path
from scripts.baseline_outcomes import expected_failure, provider_interruption


def accounted_scores(output, benchmark, summary, rows, arm="deepscholar"):
    if summary.get("status") not in ("completed", "completed_with_failures"):
        return False
    if benchmark == "researchqa":
        entries = [json.loads(line) for line in (output / "per_question.jsonl").read_text().splitlines()]
        by_case = {e["case_id"]: e for e in entries}
        return len(entries) == len(rows) and all(
            by_case.get(r["case_id"], {}).get("status") ==
            ("generation_failed" if r.get("expected_failure") else "completed") for r in rows)
    from experiments.deepscholar_quality.dsbench import EVAL_METRICS
    cells = summary["arms"][arm]["per_question"]
    adjusted = {}
    for metric in EVAL_METRICS:
        total = 0.
        for r in rows:
            cell = cells.get(str(int(r["case_id"][1:])), {}).get(metric, {})
            if r.get("expected_failure"):
                if cell.get("error_type") != "missing_report":
                    return False
            elif cell.get("status") == "completed":
                total += cell["value"]
            else:
                return False
        adjusted[metric] = total / len(rows)
    summary["per_metric_all_zero_for_expected_failures"] = adjusted
    return True

from scripts.baseline_release import load_release, released_arm, verify_artifact


def main():
    release, _ = load_release()
    arm = released_arm(release)
    phase = next(p for p in release["phases"] if p["name"] == os.environ["DS_PHASE"])
    verify_artifact(release, phase["manifest"])
    items = json.loads(Path(phase["manifest"]).read_text())
    output = Path(release["output_root"]) / phase["name"]
    rows = []
    for item in items:
        run = output / "runs" / arm / item["case_id"]
        row = {"case_id": item["case_id"], "status": "not_completed"}
        if (run / "outcome.json").exists():
            row.update(json.loads((run / "outcome.json").read_text()))
            row["expected_failure"] = expected_failure(run, row)
            row["provider_interruption"] = provider_interruption(run, row)
        if (run / "resources.json").exists():
            row["tokens"] = json.loads((run / "resources.json").read_text())["reported_tokens"]
        rows.append(row)
    scores = {}
    for judge in ("llama", "mistral"):
        path = output / ("score-" + judge) / "summary.json"
        scores[judge] = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
    passed = all(
        r["status"] == "completed" or r.get("expected_failure") for r in rows)
    passed = passed and all(accounted_scores(output / ("score-" + j), phase["benchmark"], s, rows, arm)
                            for j, s in scores.items())
    result = {
        "phase": phase["name"], "architecture": arm, "status": "completed" if passed else "blocked_after_failure",
        "total_questions": len(rows), "n_completed": sum(r["status"] == "completed" for r in rows),
        "total_generation_tokens": sum(r.get("tokens", 0) for r in rows),
        "n_expected_failures": sum(bool(r.get("expected_failure")) for r in rows),
        "n_provider_interruptions": sum(bool(r.get("provider_interruption")) for r in rows),
        "scores": scores, "generation": rows,
        "published_judge_comparable": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "stage-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "generation"}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
