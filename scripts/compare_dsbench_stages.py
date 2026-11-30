"""Compare frozen DeepScholar-Bench stage summaries without rerunning either arm."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def compare(native, tools):
    stages = (native, tools)
    arms = ("deepscholar", "planner_tools")
    rows = [{r["case_id"]: r for r in s["generation"]} for s in stages]
    if set(rows[0]) != set(rows[1]) or len(rows[0]) != 63:
        raise ValueError("Expected matching 63-paper suites")
    completed = [{q for q, r in rs.items() if r["status"] == "completed"} for rs in rows]
    paired = sorted(completed[0] & completed[1])

    def scores(stage, arm, judge, metric, cases, include_failures=False):
        cells = stage["scores"][judge]["arms"][arm]["per_question"]
        for case in cases:
            row = rows[arms.index(arm)][case]
            cell = cells.get(str(int(case[1:])), {}).get(metric, {})
            if row["status"] == "completed" and cell.get("status") == "completed":
                yield case, cell["value"]
            elif include_failures and row.get("expected_failure"):
                yield case, 0.0

    result = {
        "papers": len(rows[0]), "paired_reports": len(paired),
        "arms": {
            arm: {"completed_reports": len(done), "reported_tokens": s["total_generation_tokens"],
                  "failed_by_kind": dict(Counter(
                      r.get("expected_failure") or "unclassified" for r in rs.values()
                      if r["status"] == "failed"))}
            for arm, rs, done, s in zip(arms, rows, completed, stages)
        },
        "judges": {},
    }
    for judge, summary in native["scores"].items():
        metrics = summary["metrics"]
        by_metric = result["judges"][judge] = {}
        for metric in metrics:
            p, t = [dict(scores(s, a, judge, metric, paired)) for s, a in zip(stages, arms)]
            ids = sorted(p.keys() & t.keys())
            all_scores = [dict(scores(s, a, judge, metric, rows[0], True))
                          for s, a in zip(stages, arms)]
            by_metric[metric] = {
                "n_paired_scores": len(ids),
                "paired_mean": {a: mean(v[q] for q in ids) if ids else None
                                for a, v in zip(arms, (p, t))},
                "paired_tool_minus_native": mean(t[q] - p[q] for q in ids) if ids else None,
                "all_63_zero_for_generation_failures": {
                    a: mean(v.values()) if len(v) == 63 else None
                    for a, v in zip(arms, all_scores)
                },
                "n_accounted_scores": {a: len(v) for a, v in zip(arms, all_scores)},
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("tools", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(*(json.loads(p.read_text()) for p in (args.native, args.tools))), indent=2))


if __name__ == "__main__":
    main()
