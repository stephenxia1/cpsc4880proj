"""Summarize a citation-hop sweep: REFERENCE.json, judge summaries and a Markdown table.

    python -m experiments.deepscholar_quality.summarize_sweep --sweep-dir results/matched-300k-hop-v1 \
        --output results/retained-matched-300k-hop-v1 --report reports/citation-hop-depth-sweep-results.md

Reads each arm's newest completed attempt (<sweep-dir>/<arm>-a<N>/) and each judge's
newest completed score (<sweep-dir>/score-<model>-a<N>/summary.json). Only aggregate,
non-restricted numbers are written; answers and traces stay in the sweep directory.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil

from mot.policy import normalize_url

ARMS = ["deepscholar", "simple", "mot", "mot_no_specialization", "mot_hop_d1", "mot_hop_d2", "mot_hop_d3"]
JUDGE_SHORT = {
    "Qwen/Qwen3-8B": "qwen3-8b",
    "microsoft/phi-4": "phi4",
    "AtlaAI/Selene-1-Mini-Llama-3.1-8B": "selene-llama31-8b",
    "mistralai/Mistral-Small-24B-Instruct-2501": "mistral-small-24b",
}
URL_LINK = re.compile(r"https?://[^\s)\]>\"']+")


def _json(path):
    return json.loads(Path(path).read_text())


def _attempt(path):
    match = re.search(r"-a(\d+)$", path.name)
    return int(match.group(1)) if match else 0


def newest_completed(sweep, prefix, marker, done):
    found = [p for p in sweep.glob(f"{prefix}-a*") if p.is_dir() and (p / marker).exists() and done(p)]
    return max(found, key=_attempt) if found else None


def run_metrics(run):
    outcome, resources = _json(run / "outcome.json"), _json(run / "resources.json")
    metrics = _json(run / "profile-metrics.json")
    stats = _json(run / "stats.json")
    intro = (run / "intro.md").read_text()
    sources = _json(run / "sources.json")
    pool = run / "comparison-source-pool.RESTRICTED.json"
    events = [e for e in resources["events"] if e.get("kind") == "model" and e.get("status") == "completed"]
    # Any source link counts (wide-corpus answers cite DOI and Semantic Scholar URLs too);
    # normalize_url maps every arXiv abs/pdf/version link to one key.
    links = URL_LINK.findall(intro)
    cited = {normalize_url(link.rstrip(".,;")) for link in links} - {""}
    final_ids = {normalize_url(str(s.get("url", ""))) for s in sources} - {""}
    audit = metrics.get("comparison_audit", [])
    row = {
        "architecture": outcome.get("architecture"), "result_directory": run.name,
        "status": outcome["status"], "error": outcome.get("error"),
        "prompt_tokens": sum(e["prompt_tokens"] for e in events),
        "completion_tokens": sum(e["completion_tokens"] for e in events),
        "total_tokens": resources["reported_tokens"], "model_calls": resources["model_calls"],
        "retrieval_calls": resources["retrieval_calls"],
        "acquisition_queries": resources.get("acquisition_queries"),
        "pipeline_seconds": metrics.get("pipeline_elapsed_seconds"),
        "stage_tokens": {s["stage"]: s["reported_tokens"] for s in metrics.get("stages", [])},
        "acquired_source_count": len(_json(pool)) if pool.exists() else None,
        "final_source_count": len(sources), "word_count": len(intro.split()),
        "explicit_url_citations": len(links), "unique_cited_arxiv_ids": len(cited),
        "uncited_outside_final": len(cited - final_ids),
        "filter_budget_fallback": any(a.get("fallback") for a in audit),
        "budget_handoff": any("handoff" in a for a in audit),
    }
    hop = [a["hop_summary"] for a in audit if "hop_summary" in a]
    if hop:
        row["citation_hop"] = {
            **hop[0],
            "final_source_depth_counts": stats.get("citation_hop", {}).get("final_source_depth_counts"),
            "steps": [{k: a.get(k) for k in ("hop_step", "executed_workflow", "seed_depth",
                                             "result_depth", "returned_sources", "selected_sources")}
                      for a in audit if a.get("executed_tool") == "citation_hop"],
            "stopped_early": any("hop_stop" in a for a in audit),
            "citation_graph_keyed": outcome.get("citation_graph_keyed"),
        }
    return row


def summarize(sweep, output, report=None, jobs=None):
    sweep, output = Path(sweep), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    job_rows = [json.loads(line) for line in Path(jobs).read_text().splitlines()] if jobs and Path(jobs).exists() else []
    job_of = {(j.get("kind"), j.get("name"), j.get("output")): j for j in job_rows}
    runs = []
    for arm in ARMS:
        run = newest_completed(sweep, arm, "outcome.json",
                               lambda p: _json(p / "outcome.json")["status"] == "completed")
        if run is None:
            attempts = sorted(sweep.glob(f"{arm}-a*"), key=_attempt)
            last = attempts[-1] if attempts else None
            runs.append({"arm": arm, "architecture": arm, "status": "missing" if last is None else "failed",
                         "error": (_json(last / "outcome.json").get("error")
                                   if last and (last / "outcome.json").exists() else None)})
            continue
        row = {"arm": arm, **run_metrics(run)}
        job = job_of.get(("generate", arm, str(run)))
        if job:
            row.update(job_id=job.get("job_id"), gpu_allocation=job.get("elapsed"))
        runs.append(row)
    judges = {}
    for model, short in JUDGE_SHORT.items():
        score = newest_completed(sweep, f"score-{model.replace('/', '__')}", "summary.json",
                                 lambda p: _json(p / "summary.json")["status"] == "completed")
        if score is None:
            continue
        summary = _json(score / "summary.json")
        judges[model] = summary
        shutil.copy(score / "summary.json", output / f"score-{short}-summary.json")
        for row in runs:
            if row["arm"] in summary["arms"]:
                row[f"coverage_{short.replace('-', '_')}_percent"] = summary["arms"][row["arm"]]["coverage_percent"]
    requests = [json.loads((sweep / r["result_directory"] / "request.json").read_text())
                for r in runs if r.get("result_directory")]
    # The sweep's shared ceiling, as the runs' ledgers recorded it (300k, or 600k for OpenAlex).
    limits = next((json.loads((sweep / r["result_directory"] / "resources.json").read_text())["limits"]
                   for r in runs if r.get("result_directory")), {})
    example = requests[0]["example_id"] if requests else None
    reference = {
        "reference_id": f"{sweep.name}-single-development-case",
        "scope": (f"One approved ResearchQA development case (example {example}); "
                  "all seven arms regenerated at one commit on the same allocation type. "
                  "Not a benchmark average or quality evaluation."),
        "example_id": example, "original_id": requests[0].get("original_id") if requests else None,
        "model": "Qwen/Qwen3-8B",
        "total_model_token_ceiling": limits.get("total_model_tokens"),
        "synthesis_reserve_tokens": limits.get("synthesis_reserve_tokens"),
        "acquisition_actions_per_arm": 4, "runs": runs,
        "judges": {m: {"revision": s["protocol"]["revision"], "rubric_sha256": s["protocol"]["rubric_sha256"]}
                   for m, s in judges.items()},
        "metric_definitions": {
            "explicit_url_citations": "source links (any URL) in intro.md",
            "unique_cited_arxiv_ids": "distinct cited sources among those links (normalized URLs; name kept for v1-v3 compatibility)",
            "uncited_outside_final": "cited sources not among the final sources",
            "acquired_source_count": "papers admitted to the shared pool before filtering",
            "citation_hop.pool_depth_counts": "pool papers per hop depth (0 = search result)",
            "citation_hop.final_source_depth_counts": "final sources per hop depth after native filter/rank",
        },
        "caveats": [
            "Single question, single replicate; one rubric step moves coverage by 100/(4*items) points.",
            "Equal resource ceilings do not imply equal consumption; compare total_tokens.",
            "Local open-weight judges; not comparable to published GPT-judge scores.",
            "Structural citation counts do not establish factual citation support.",
        ],
    }
    if jobs:
        reference["jobs"] = job_rows
    (output / "REFERENCE.json").write_text(json.dumps(reference, indent=2) + "\n")
    table = markdown(runs, judges)
    if report:
        Path(report).write_text(
            f"<!-- Generated by experiments/deepscholar_quality/summarize_sweep.py from {sweep.name}; "
            "do not edit by hand. -->\n\n" + table)
    return reference, table


def _fmt(value, digits=0):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}" if isinstance(value, (int, float)) else str(value)


def markdown(runs, judges):
    shorts = [JUDGE_SHORT[m] for m in judges]
    head = ["Arm", "Status", "Tokens", "Calls", "Pool → final", "Words", "Cites (unique)",
            *[f"{s} (%)" for s in shorts]]
    lines = ["## Generation and rubric coverage", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for row in runs:
        cells = [row["arm"], row["status"], _fmt(row.get("total_tokens")), _fmt(row.get("model_calls")),
                 f"{_fmt(row.get('acquired_source_count'))} → {_fmt(row.get('final_source_count'))}",
                 _fmt(row.get("word_count")),
                 f"{_fmt(row.get('explicit_url_citations'))} ({_fmt(row.get('unique_cited_arxiv_ids'))})",
                 *[_fmt(row.get(f"coverage_{s.replace('-', '_')}_percent"), 2) for s in shorts]]
        lines.append("| " + " | ".join(cells) + " |")
    hop_rows = [r for r in runs if "citation_hop" in r]
    if hop_rows:
        lines += ["", "## Citation-hop depth", "",
                  "| Arm | Max depth | Hops run | Deepest reached | Pool per depth | Final sources per depth | Stopped early |",
                  "|---|---|---|---|---|---|---|"]
        for row in hop_rows:
            h = row["citation_hop"]
            fmt = lambda d: ", ".join(f"d{k}: {v}" for k, v in sorted((d or {}).items())) or "—"
            lines.append(f"| {row['arm']} | {h['max_hop_depth']} | "
                         f"{h['hops_executed']} | {h['max_depth_reached']} | {fmt(h['pool_depth_counts'])} | "
                         f"{fmt(h['final_source_depth_counts'])} | {'yes' if h['stopped_early'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument("--jobs")
    args = parser.parse_args()
    _, table = summarize(args.sweep_dir, args.output, args.report, args.jobs)
    print(table)


if __name__ == "__main__":
    main()
