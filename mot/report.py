"""One table over every run: python -m mot.report [results_dir] > summary.csv

Per run: headline metric(s) from scores/summary.json, plus cost from the traces (mean leaf
tool calls per query, split by tool; refusals; mean latency). The per-tool counts are the
tool-call profile Phase 3a needs.
"""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from .citations import parse_cites

HEADLINE = {
    "researchqa": ["coverage", "n_scored"],
    "researchqa_dev": ["coverage", "n_scored"],
    "deepscholar": ["geometric_mean", "reference_coverage", "document_importance"],
    "drb2": ["total", "info_recall", "n_judged"],
}


def _flatten_calls(calls: list) -> list:
    """Tool calls in a dr_agent full_traces; when the answer fallback ran, upstream nests the
    search agent's whole trace as the single entry of tool_calls."""
    flat = []
    for call in calls or []:
        if isinstance(call, dict) and "tool_calls" in call and "tool_name" not in call:
            flat += _flatten_calls(call["tool_calls"])
        elif isinstance(call, dict):
            flat.append(call)
    return flat


def output_profile(run_dir: Path) -> dict:
    """Tool calls per query from outputs.jsonl, for runs without traces.jsonl (the official
    DR Tulu CLI). Counts what the agent issued, including calls refused over its limit."""
    path = run_dir / "outputs.jsonl"
    if not path.exists():
        return {}
    per_query, per_tool, over_limit = [], Counter(), 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            calls = _flatten_calls((json.loads(line).get("full_traces") or {}).get("tool_calls"))
            # Calls past max_tool_calls are recorded by the client but never run; our traces
            # never see them, so keep them out of the counts to stay comparable.
            refused = [c for c in calls if str(c.get("error") or "").lower().startswith("exceed allowed tool call")]
            ran = [c for c in calls if c not in refused]
            over_limit += len(refused)
            per_query.append(len(ran))
            per_tool.update(c.get("tool_name", "?") for c in ran)
    if not per_query:
        return {}
    n = len(per_query)
    out = {"queries": n, "tool_calls_mean": round(statistics.mean(per_query), 2),
           "tool_calls_median": statistics.median(per_query), "profile_source": "outputs",
           "refused_over_limit": round(over_limit / n, 2)}
    out.update({f"calls_{tool}": round(c / n, 2) for tool, c in sorted(per_tool.items())})
    return out


def trace_profile(run_dir: Path) -> dict:
    path = run_dir / "traces.jsonl"
    if not path.exists():
        return output_profile(run_dir)
    per_query, per_tool, refused, n, chain_failed = [], Counter(), Counter(), 0, 0
    llm_calls, prompt_chars, completion_chars = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("failed"):
                continue
            n += 1
            calls = [e for e in row["events"] if e["kind"] == "tool_call"]
            ran = [e for e in calls if not e.get("refused")]
            per_query.append(len(ran))
            per_tool.update(e["tool"] for e in ran)
            refused.update(e["refused"] for e in calls if e.get("refused"))
            chain_failed += sum(e["kind"] == "chain_failed" for e in row["events"])
            gens = [e for e in row["events"] if e["kind"] == "llm_call"]
            llm_calls.append(len(gens))
            prompt_chars.append(sum(e.get("prompt_chars") or 0 for e in gens))
            completion_chars.append(sum(e.get("completion_chars") or 0 for e in gens))
    if not n:
        return {}
    out = {
        "queries": n,
        "tool_calls_mean": round(statistics.mean(per_query), 2),
        "tool_calls_median": statistics.median(per_query),
        "browse_failed": round(chain_failed / n, 2),  # page reader failed; the agent saw nothing
    }
    if any(llm_calls):  # compute per query, every model call including the page reader
        out["llm_calls_mean"] = round(statistics.mean(llm_calls), 1)
        out["prompt_kchars_mean"] = round(statistics.mean(prompt_chars) / 1000, 1)
        out["completion_kchars_mean"] = round(statistics.mean(completion_chars) / 1000, 1)
    out.update({f"calls_{tool}": round(c / n, 2) for tool, c in sorted(per_tool.items())})
    out.update({f"refused_{why}": round(c / n, 2) for why, c in sorted(refused.items())})
    return out


def output_stats(run_dir: Path) -> dict:
    """Latency, and citation health: cites per answer and the share of cited ids that resolve
    to a source some agent actually saw (unresolvable ids are invented or copied from the
    prompt's examples, and are dropped from every benchmark export)."""
    path = run_dir / "outputs.jsonl"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = {}
    latencies = [r["meta"]["latency_s"] for r in rows if "meta" in r]  # absent for the official CLI
    if latencies:
        out["latency_mean_s"] = round(statistics.mean(latencies), 1)
    with_sources = [r for r in rows if "sources" in r]
    if with_sources:
        cites = [parse_cites(r["final_response"]) for r in with_sources]
        ids = [(sid, r["sources"]) for r, c in zip(with_sources, cites) for group, _ in c for sid in group]
        out["cites_per_answer"] = round(sum(len(c) for c in cites) / len(with_sources), 2)
        out["cited_ids_valid"] = round(sum(sid in sources for sid, sources in ids) / len(ids), 3) if ids else None
        out["answers_without_cites"] = round(sum(not c for c in cites) / len(with_sources), 3)
    return out


def by_system(rows: list) -> list:
    """Replicates of the same system on the same benchmark: mean and sample sd of each number."""
    groups = {}
    for row in rows:
        # Only standard run ids; suffixed runs (RUN_SUFFIX=_smoke, dev slices) stay out.
        if row["run_id"] != f"{row['benchmark']}__{row['system']}__r{row['replicate']}":
            continue
        groups.setdefault((row["benchmark"], row["system"]), []).append(row)
    out = []
    for (benchmark, system), group in sorted(groups.items()):
        summary = {"benchmark": benchmark, "system": system, "replicates": len(group)}
        keys = list(dict.fromkeys(k for r in group for k in r if k not in ("run_id", "benchmark", "system", "replicate")))
        for key in keys:
            if key.startswith(("calls_", "refused_", "browse_failed")):
                # Profile counts are only written when nonzero: absent means 0 for any
                # replicate that has a profile at all.
                values = [r.get(key, 0) for r in group if "queries" in r]
            else:
                values = [r[key] for r in group if isinstance(r.get(key), (int, float))]
            if not values:
                continue
            summary[key] = round(statistics.mean(values), 3)
            if len(values) > 1:
                summary[f"{key}_sd"] = round(statistics.stdev(values), 3)
            if key in HEADLINE.get(benchmark, []):
                summary[f"{key}_n"] = len(values)  # replicates scored so far
        out.append(summary)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir", nargs="?", default="results", type=Path)
    p.add_argument("--by-system", action="store_true", help="average replicates (mean and sd per system and benchmark)")
    args = p.parse_args()
    rows = []
    for manifest_path in sorted(args.results_dir.glob("*/run.json")):
        run_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = {
            "run_id": manifest["run_id"],
            "benchmark": manifest["benchmark"],
            "system": manifest["system"].get("name") or Path(manifest["system_file"]).stem,
            "replicate": manifest["replicate"],
        }
        # Official score if there is one, else a dev score from an open-model judge.
        for name in ("summary.json", "summary_local.json"):
            summary_path = run_dir / "scores" / name
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                for key in HEADLINE.get(manifest["benchmark"], []):
                    row[key] = summary.get(key)
                row["judge"] = summary.get("judge")
                break
        row.update(output_stats(run_dir))
        row.update(trace_profile(run_dir))
        rows.append(row)
    if args.by_system:
        rows = by_system(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
