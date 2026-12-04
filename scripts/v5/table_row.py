"""Table 1 (DeepScholar-Bench) rows from per-paper cells: the v5 row, the v4 fidelity check, and
every row recomputed on one common paper set.

  python3 scripts/v5/table_row.py [cluster/runs/044-v5-rescore] [cluster/runs/042-v5-collect/suites]

Runs locally on committed files and writes <rescore folder>/table-row.json. If the rescore
summaries are not there yet, v5's document importance and nugget coverage are left empty.

Part A, the v5 row and the v4 fidelity check. v5's mean on three paper sets, because the
published rows do not share one set:
  own57  - the 57 papers v5 completed (how the published v5 row was computed);
  base56 - the 56 papers v5 and DeepScholar-base both completed (how "Ours" mostly was);
  all55  - the 55 papers every system completed (Simple RAG, DeepScholar-base, v1, v2).
New cells come from the rescore. The original cells sit beside them, and so does v4 against
the published "Ours" row.

Part B, all seven rows on the 55 papers every system completed, each beside its published
values, with the paper set (or sets) each published value matches to the printed precision
(rounding half up; "~" marks a set that matches only when the mean is first rounded to 4 places).
Candidate sets: the system's own completed papers, the common 55, and the papers it shares
with each other system ("&base" = also completed by DeepScholar-base, ...).
Cell sources, as the published table used them:
  Simple RAG       qwen35-simple-v1; document importance = its Selene run's 16 cells plus the
                   47 cells of its score-importance-repair (judge-free)
  DeepScholar-base qwen35-baselines-1m-v8-dsbench; nugget coverage from
                   qwen35-forced-ablation-v1/nugget-repair (arm deepscholar), since the suite's
                   own nugget cells are the broken zeros
  v1..v4           their own suites
  v5               original cells for the four metrics its judges scored correctly; the 044
                   rescore for document importance and nugget coverage
Reference coverage and document importance are judge-free; they are taken from the Selene run.

Part C, exact two-sided sign tests of Ours (v4) against DeepScholar-base on every Table 1 column
and on tokens per paper, ties dropped, on the 56 papers the paper's p-values were computed on
(a check: it reproduces the published win/loss counts) and on the common 55.
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from math import comb
from pathlib import Path
from statistics import mean

RESCORE = Path(sys.argv[1] if len(sys.argv) > 1 else "cluster/runs/044-v5-rescore")
SUITES = Path(sys.argv[2] if len(sys.argv) > 2 else "cluster/runs/042-v5-collect/suites")
SYSTEMS = {  # key: (Table 1 label, suite folder, arm)
    "simple": ("Simple RAG", "qwen35-simple-v1", "simple"),
    "base": ("DeepScholar-base", "qwen35-baselines-1m-v8-dsbench", "deepscholar"),
    "v4": ("Ours", "qwen35-facet-mot-v4", "facet_mot_v4"),
    "v2": ("w/ per-seed search", "qwen35-facet-mot-v2", "facet_mot_v2"),
    "v1": ("w/ per-seed, w/o grouping", "qwen35-facet-mot-v1", "facet_mot"),
    "v3": ("w/ per-paper notes", "qwen35-facet-mot-v3", "facet_mot_v3"),
    "v5": ("w/ summary retained", "qwen35-facet-mot-v5", "facet_mot_v5"),
}
METRICS = ("reference_coverage", "document_importance", "nugget_coverage", "organization", "cite_p", "claim_coverage")
JUDGE_FREE = ("reference_coverage", "document_importance")
JUDGES = ("llama", "mistral")
COLUMNS = [(m, "llama") for m in JUDGE_FREE] + [(m, j) for m in METRICS[2:] for j in JUDGES]
PUBLISHED = {  # paper/main.tex, Table 1: tokens (k), then COLUMNS order (None = "--")
    "simple": (10.2, 0.109, 0.251, 0.173, 0.251, 0.718, 0.273, 0.643, 0.726, 0.312, 0.748),
    "base": (331.3, 0.192, 0.223, 0.187, 0.311, 0.655, 0.509, 0.413, 0.527, 0.234, 0.578),
    "v4": (295.5, 0.276, 0.424, 0.216, 0.311, 0.866, 0.634, 0.698, 0.814, 0.382, 0.850),
    "v2": (284.9, 0.212, 0.294, 0.207, 0.295, 0.773, 0.491, 0.735, 0.849, 0.389, 0.863),
    "v1": (268.0, 0.193, 0.310, 0.197, 0.302, 0.546, 0.500, 0.434, 0.533, 0.239, 0.598),
    "v3": (293.7, 0.217, 0.571, 0.191, 0.290, 0.746, 0.500, 0.598, 0.672, 0.344, 0.669),
    "v5": (290.4, 0.258, None, None, None, 0.518, 0.474, 0.619, 0.727, 0.358, 0.757),
}


def load(path):
    return json.loads(Path(path).read_text())


def suite(key, rel):
    return load(SUITES / SYSTEMS[key][1] / rel)


def cells_of(summary, arm, metric):
    pq = summary["arms"][arm]["per_question"]
    return {int(q): c[metric]["value"] for q, c in pq.items() if metric in c and c[metric]["status"] == "completed"}


have_rescore = all((RESCORE / f"score-{j}/summary.json").is_file() for j in JUDGES)
rescored = {j: load(RESCORE / f"score-{j}/summary.json") for j in JUDGES} if have_rescore else {}


def cells(key, metric, judge, source="table"):
    """Per-paper cells of one system as the table uses them (source="original" for v5's suite)."""
    arm = SYSTEMS[key][2]
    if key == "v5" and source == "table" and metric in ("document_importance", "nugget_coverage"):
        return cells_of(rescored[judge], arm, metric) if have_rescore else {}
    if key == "base" and metric == "nugget_coverage":
        return cells_of(load(SUITES / f"qwen35-forced-ablation-v1/nugget-repair/dsbench_63/score-{judge}/summary.json"),
                        arm, metric)
    out = cells_of(suite(key, f"dsbench_63/score-{judge}/summary.json"), arm, metric)
    if key == "simple" and metric == "document_importance":
        out.update(cells_of(suite(key, "dsbench_63/score-importance-repair/summary.json"), arm, metric))
    return out


stage = {k: suite(k, "dsbench_63/stage-summary.json") for k in SYSTEMS}
done = {k: {int(g["case_id"][1:]) for g in s["generation"] if g["status"] == "completed"} for k, s in stage.items()}
tokens = {k: {int(g["case_id"][1:]): g["tokens"] for g in s["generation"] if g["status"] == "completed"}
          for k, s in stage.items()}
common = set.intersection(*done.values())
assert done["v4"] == done["v5"], "v4 and v5 completed different papers"


def on(values, papers):
    ids = sorted(papers & values.keys())
    return {"n": len(ids), "mean": round(mean(values[q] for q in ids), 4) if ids else None,
            "missing": sorted(papers - values.keys())}


out = {"completed_papers": {k: len(v) for k, v in done.items()}, "common_papers": sorted(common),
       "rescore_present": have_rescore}

# ---------------------------------------------------------------- A. v5 row and v4 fidelity
print(f"Completed papers: { {k: len(v) for k, v in done.items()} }; common to all seven: {len(common)}")
if have_rescore:
    sets = {"own57": done["v5"], "base56": done["v5"] & done["base"], "all55": common}
    out["fidelity"] = {}
    for key in ("v5", "v4"):
        arm = SYSTEMS[key][2]
        print(f"\n===== A. {key} ({arm}): rescored vs original cells; tokens per completed paper "
              f"{mean(tokens[key].values()) / 1000:.1f}k over {len(tokens[key])} papers")
        res = out["fidelity"][key] = {}
        for i, (metric, judge) in enumerate(COLUMNS):
            new = cells_of(rescored[judge], arm, metric)
            old = cells(key, metric, judge, source="original")
            both = sorted(new.keys() & old.keys())
            e = res[f"{metric}/{judge}"] = {
                "rescored": {s: on(new, p) for s, p in sets.items()},
                "original": {s: on(old, p) for s, p in sets.items()},
                "cells_equal": sum(new[q] == old[q] for q in both), "cells_common": len(both),
                "max_abs_diff": round(max((abs(new[q] - old[q]) for q in both), default=0.0), 6),
                "published": PUBLISHED[key][1 + i]}
            r, o = e["rescored"], e["original"]
            print(f"  {metric:20s} {judge:7s} rescored " + "  ".join(f"{s} {r[s]['mean']} (n={r[s]['n']})" for s in sets)
                  + f"\n  {'':28s} original " + "  ".join(f"{s} {o[s]['mean']} (n={o[s]['n']})" for s in sets)
                  + f"\n  {'':28s} cells equal {e['cells_equal']}/{e['cells_common']}, max |diff| {e['max_abs_diff']},"
                  f" published {e['published']}")
        for metric in JUDGE_FREE:
            same = cells_of(rescored["llama"], arm, metric) == cells_of(rescored["mistral"], arm, metric)
            res[f"{metric}/same_in_both_judge_runs"] = same
            print(f"  {metric}: identical in both judge runs: {same}")
else:
    print(f"\n(no rescore summaries in {RESCORE}: part A skipped, v5 document importance and nugget coverage empty)")

# ---------------------------------------------------------------- B. all rows on the common set
candidates = {k: {"own": done[k], "common55": common,
                  **{f"&{o}": done[k] & done[o] for o in SYSTEMS if o != k}} for k in SYSTEMS}


def half_up(x, digits):
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def matches(values, k, published, digits):
    """Sets whose mean rounds to the published value; "~" marks a match only after rounding to
    4 decimals first (double rounding, e.g. 0.54545 -> 0.5455 -> 0.546)."""
    if published is None:
        return []
    found = []
    for name, papers in candidates[k].items():
        ids = papers & values.keys()
        if not ids:
            continue
        m = mean(values[q] for q in ids)
        if half_up(m, digits) == published:
            found.append(f"{name}({len(ids)})")
        elif digits < 4 and half_up(half_up(m, 4), digits) == published:
            found.append(f"~{name}({len(ids)})")
    return found


print(f"\n===== B. every row on the {len(common)} papers all seven systems completed "
      f"(missing for all of them: {sorted(set(range(63)) - common)})")
out["common_set_rows"] = {}
for k, (label, _, _) in SYSTEMS.items():
    pub = PUBLISHED[k]
    tok = {q: t / 1000 for q, t in tokens[k].items()}
    row = out["common_set_rows"][k] = {"label": label, "columns": {}}
    row["columns"]["tokens_k"] = {"common": round(mean(tok[q] for q in common), 1), "published": pub[0],
                                  "published_matches": matches(tok, k, pub[0], 1)}
    for i, (metric, judge) in enumerate(COLUMNS):
        vals = cells(k, metric, judge)
        c = on(vals, common)
        row["columns"][f"{metric}/{judge}"] = {
            "common": c["mean"], "n": c["n"], "missing_cells": c["missing"],
            "published": pub[1 + i], "published_matches": matches(vals, k, pub[1 + i], 3)}
    print(f"\n{label} ({k})")
    for col, e in row["columns"].items():
        n = "" if col == "tokens_k" or e["n"] == len(common) else f" (n={e['n']}, no cell for {e['missing_cells']})"
        print(f"  {col:30s} common {e['common']}{n} | published {e['published']} matches {e['published_matches'] or '-'}")

# ---------------------------------------------------------------- C. sign tests, Ours vs base
# Exact two-sided sign test on per-paper cells, ties (equal values) dropped. A win means Ours
# scores higher, or for tokens uses fewer. "paired56" is the pairing the paper's p-values used
# (the 56 papers Ours and DeepScholar-base both completed); "common55" is the proposed set.
PUBLISHED_P = {  # (current main.tex line 91, main.tex before commit b648048 line 91)
    "reference_coverage/llama": ("p<=0.001", "p<1e-4"),
    "document_importance/llama": ("p<=0.001", "p=0.001"),
    "cite_p/llama": ("p<=0.001", "p<1e-10"), "cite_p/mistral": ("p<=0.001", "p<1e-10"),
    "claim_coverage/mistral": (None, "p<1e-11"),
}
PUBLISHED_WL = {  # reports/project-overview-and-progress-report.md at 2816e7b, lines 130-132
    "reference_coverage/llama": "30W/5L", "document_importance/llama": "36W/13L",
    "cite_p/llama": "52W/4L", "cite_p/mistral": "52W/4L", "claim_coverage/mistral": "51W/3L",
}


def sign_test(a, b, papers, lower_is_better=False):
    ids = sorted(papers & a.keys() & b.keys())
    wins = sum((a[q] < b[q]) if lower_is_better else (a[q] > b[q]) for q in ids)
    ties = sum(a[q] == b[q] for q in ids)
    losses = len(ids) - wins - ties
    n, k = wins + losses, min(wins, losses)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"pairs": len(ids), "wins": wins, "losses": losses, "ties": ties, "p": p,
            "no_pair": sorted(papers - (a.keys() & b.keys()))}


sign_sets = {"paired56": done["v4"] & done["base"], "common55": common}
out["sign_tests_ours_vs_base"] = {}
print(f"\n===== C. exact two-sided sign tests, Ours vs DeepScholar-base (ties dropped)")
tests = [("tokens", tokens["v4"], tokens["base"], True)] + \
        [(f"{m}/{j}", cells("v4", m, j), cells("base", m, j), False) for m, j in COLUMNS]
for col, a, b, lower in tests:
    res = out["sign_tests_ours_vs_base"][col] = {s: sign_test(a, b, p, lower) for s, p in sign_sets.items()}
    res["published_p"] = PUBLISHED_P.get(col)
    res["published_wl"] = PUBLISHED_WL.get(col)
    line = "  ".join(f"{s}: {r['wins']}W/{r['losses']}L/{r['ties']}T p={r['p']:.2g}"
                     + (f" (no pair for {r['no_pair']})" if r["no_pair"] else "") for s, r in res.items()
                     if s in sign_sets)
    pub = ""
    if col in PUBLISHED_P:
        now, before = PUBLISHED_P[col]
        pub = f" | published {PUBLISHED_WL[col]}; p: main.tex now {now or '-'}, before b648048 {before}"
    print(f"  {col:28s} {line}{pub}")

(RESCORE / "table-row.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"\nwrote {RESCORE / 'table-row.json'}")
