"""Table 1 row for the summary-retained (v5) run, from the 044 rescore and the 042 suite copies.

  python3 scripts/v5/table_row.py [cluster/runs/044-v5-rescore] [cluster/runs/042-v5-collect/suites]

Runs locally on committed files. For every metric it prints the v5 mean on three paper sets,
because the existing Table 1 rows do not share one set:
  own57  - the 57 papers v5 completed (how the current v5 row was computed);
  base56 - the 56 papers v5 and DeepScholar-base both completed (how "Ours" was computed);
  all55  - the 55 papers DeepScholar-base, v1, v2, v3, v4 and v5 all completed (Simple RAG,
           DeepScholar-base and two ablation rows).
New cells come from the rescore; for the four metrics the v5 judges already scored correctly,
the original cells are shown beside the rescored ones. It also repeats this for v4 against the
published "Ours" row as the fidelity check, and writes everything to <rescore>/table-row.json.
"""
import json
import sys
from pathlib import Path
from statistics import mean

RESCORE = Path(sys.argv[1] if len(sys.argv) > 1 else "cluster/runs/044-v5-rescore")
SUITES = Path(sys.argv[2] if len(sys.argv) > 2 else "cluster/runs/042-v5-collect/suites")
NAMES = {"base": "qwen35-baselines-1m-v8-dsbench", "v1": "qwen35-facet-mot-v1", "v2": "qwen35-facet-mot-v2",
         "v3": "qwen35-facet-mot-v3", "v4": "qwen35-facet-mot-v4", "v5": "qwen35-facet-mot-v5"}
ARM = {"v4": "facet_mot_v4", "v5": "facet_mot_v5"}
METRICS = ("reference_coverage", "document_importance", "nugget_coverage", "organization", "cite_p", "claim_coverage")
JUDGES = ("llama", "mistral")
PUBLISHED = {  # paper/main.tex, Table 1
    "v4": {"reference_coverage": (0.276,), "document_importance": (0.424,), "nugget_coverage": (0.216, 0.311),
           "organization": (0.866, 0.634), "cite_p": (0.698, 0.814), "claim_coverage": (0.382, 0.850)},
    "v5": {"reference_coverage": (0.258,), "organization": (0.518, 0.474), "cite_p": (0.619, 0.727),
           "claim_coverage": (0.358, 0.757)},
}

stage = {k: json.loads((SUITES / n / "dsbench_63/stage-summary.json").read_text()) for k, n in NAMES.items()}
done = {k: {int(g["case_id"][1:]) for g in s["generation"] if g["status"] == "completed"} for k, s in stage.items()}
sets = {"own57": done["v5"], "base56": done["v5"] & done["base"],
        "all55": set.intersection(*(done[k] for k in ("base", "v1", "v2", "v3", "v4", "v5")))}
assert done["v4"] == done["v5"], "v4 and v5 completed different papers"


def cells(summary, arm, metric):
    pq = summary["arms"][arm]["per_question"]
    return {int(q): c[metric]["value"] for q, c in pq.items() if metric in c and c[metric]["status"] == "completed"}


def on(values, papers):
    ids = sorted(papers & values.keys())
    return {"n": len(ids), "mean": round(mean(values[q] for q in ids), 4) if ids else None,
            "missing": sorted(papers - values.keys())}


out = {"paper_sets": {k: len(v) for k, v in sets.items()}, "rows": {}}
for key in ("v5", "v4"):
    arm = ARM[key]
    toks = [g["tokens"] for g in stage[key]["generation"] if g["status"] == "completed"]
    row = out["rows"][key] = {"tokens_per_completed_paper": round(mean(toks)), "metrics": {}}
    print(f"\n===== {key} ({arm}): tokens per completed paper {mean(toks) / 1000:.1f}k over {len(toks)} papers")
    for metric in METRICS:
        for j, judge in enumerate(JUDGES):
            if metric in ("reference_coverage", "document_importance") and judge == "mistral":
                continue  # judge-free: shown once (both judge runs are compared below)
            new_s = json.loads((RESCORE / f"score-{judge}/summary.json").read_text())
            old_s = json.loads((SUITES / NAMES[key] / f"dsbench_63/score-{judge}/summary.json").read_text())
            new, old = cells(new_s, arm, metric), cells(old_s, arm, metric)
            common = sorted(new.keys() & old.keys())
            entry = {
                "rescored": {s: on(new, p) for s, p in sets.items()},
                "original": {s: on(old, p) for s, p in sets.items()},
                "cells_equal": sum(new[q] == old[q] for q in common), "cells_common": len(common),
                "max_abs_diff": round(max((abs(new[q] - old[q]) for q in common), default=0.0), 6),
            }
            pub = PUBLISHED.get(key, {}).get(metric)
            if pub:
                entry["published"] = pub[min(j, len(pub) - 1)]
            row["metrics"][f"{metric}/{judge}"] = entry
            r, o = entry["rescored"], entry["original"]
            print(f"  {metric:20s} {judge:7s} rescored " + "  ".join(f"{s} {r[s]['mean']} (n={r[s]['n']})" for s in sets)
                  + f"\n  {'':20s} {'':7s} original " + "  ".join(f"{s} {o[s]['mean']} (n={o[s]['n']})" for s in sets)
                  + f"\n  {'':20s} {'':7s} cells equal {entry['cells_equal']}/{entry['cells_common']},"
                  f" max |diff| {entry['max_abs_diff']}" + (f", published {entry['published']}" if pub else ""))
    for metric in ("reference_coverage", "document_importance"):
        a = cells(json.loads((RESCORE / "score-llama/summary.json").read_text()), arm, metric)
        b = cells(json.loads((RESCORE / "score-mistral/summary.json").read_text()), arm, metric)
        same = a == b
        row["metrics"][f"{metric}/judges_identical"] = same
        print(f"  {metric}: identical under both judge runs: {same}")

(RESCORE / "table-row.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"\nwrote {RESCORE / 'table-row.json'}")
