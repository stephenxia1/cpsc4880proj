"""Summarize a citation-hop sweep: REFERENCE.json, judge summaries and a Markdown table.

    python -m experiments.deepscholar_quality.summarize_sweep --sweep-dir results/matched-300k-hop-v1 \
        --output results/retained-matched-300k-hop-v1 --report reports/citation-hop-depth-sweep-results.md

Reads each run's newest completed attempt (<sweep-dir>/<run>-a<N>/) and each judge's
newest completed score (<sweep-dir>/score-<model>-a<N>/summary.json). Only aggregate,
non-restricted numbers are written; answers and traces stay in the sweep directory.
Runs default to the seven v1-v3 arms; --runs names others. Replicates of one arm are named
<arm>_r<K> and also get a per-arm table of means and ranges.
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
REPLICATE = re.compile(r"^(.+)_r(\d+)$")
GROUNDING_METRICS = ("claim_coverage_percent", "cite_p_percent", "precision_among_cited_percent")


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
        # Harness robustness events (added after the matched-300k-hopq-*-v1 study).
        "relevance_filter_fallback": stats.get("relevance_filter_fallback"),
        "coordinator_retries": [{k: a.get(k) for k in ("retry", "round", "hop_step", "attempts", "reasons")}
                                for a in audit if "retry" in a],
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


def base_arm(run):
    match = REPLICATE.match(run)
    return match.group(1) if match else run


def summarize(sweep, output, report=None, jobs=None, names=None):
    names = list(names or ARMS)
    sweep, output = Path(sweep), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    job_rows = [json.loads(line) for line in Path(jobs).read_text().splitlines()] if jobs and Path(jobs).exists() else []
    job_of = {(j.get("kind"), j.get("name"), j.get("output")): j for j in job_rows}
    runs = []
    for arm in names:
        replicate = {"replicate_of": base_arm(arm)} if base_arm(arm) != arm else {}
        run = newest_completed(sweep, arm, "outcome.json",
                               lambda p: _json(p / "outcome.json")["status"] == "completed")
        if run is None:
            attempts = sorted((p for p in sweep.glob(f"{arm}-a*") if p.is_dir()), key=_attempt)
            last = attempts[-1] if attempts else None
            runs.append({"arm": arm, **replicate, "architecture": base_arm(arm),
                         "status": "missing" if last is None else "failed",
                         "error": (_json(last / "outcome.json").get("error")
                                   if last and (last / "outcome.json").exists() else None)})
            continue
        row = {"arm": arm, **replicate, **run_metrics(run)}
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
    grounding = {}
    for model, short in JUDGE_SHORT.items():
        score = newest_completed(sweep, f"grounding-{model.replace('/', '__')}", "summary.json",
                                 lambda p: _json(p / "summary.json")["status"] == "completed")
        if score is None:
            continue
        summary = _json(score / "summary.json")
        grounding[model] = summary
        shutil.copy(score / "summary.json", output / f"grounding-{short}-summary.json")
        key = short.replace("-", "_")
        for row in runs:
            metrics = summary["arms"].get(row["arm"])
            if metrics:
                for name in GROUNDING_METRICS:
                    row[f"grounding_{key}_{name}"] = metrics.get(name)
                row["cited_sentence_percent"] = metrics.get("cited_sentence_percent")
                row["citation_pairs"] = metrics.get("citation_pairs")
    requests = [json.loads((sweep / r["result_directory"] / "request.json").read_text())
                for r in runs if r.get("result_directory")]
    # The sweep's shared ceiling, as the runs' ledgers recorded it (300k, or 600k for OpenAlex).
    limits = next((json.loads((sweep / r["result_directory"] / "resources.json").read_text())["limits"]
                   for r in runs if r.get("result_directory")), {})
    example = requests[0]["example_id"] if requests else None
    reference = {
        "reference_id": f"{sweep.name}-single-development-case",
        "scope": (f"One approved ResearchQA development case (example {example}); "
                  f"all {len(names)} runs regenerated at one commit on the same allocation type. "
                  "Not a benchmark average or quality evaluation."),
        "example_id": example, "original_id": requests[0].get("original_id") if requests else None,
        "model": "Qwen/Qwen3-8B",
        "total_model_token_ceiling": limits.get("total_model_tokens"),
        "synthesis_reserve_tokens": limits.get("synthesis_reserve_tokens"),
        "acquisition_actions_per_arm": 4, "runs": runs,
        "judges": {m: {"revision": s["protocol"]["revision"], "rubric_sha256": s["protocol"]["rubric_sha256"]}
                   for m, s in judges.items()},
        "grounding_judges": {m: {"revision": s["protocol"]["revision"], "prompt_sha256": s["protocol"]["prompt_sha256"],
                                 "parser_sha256": s["protocol"]["parser_sha256"],
                                 "model_calls": s.get("model_calls"), "unparsed_replies": s.get("unparsed_replies")}
                             for m, s in grounding.items()},
        "metric_definitions": {
            "explicit_url_citations": "source links (any URL) in intro.md",
            "unique_cited_arxiv_ids": "distinct cited sources among those links (normalized URLs; name kept for v1-v3 compatibility)",
            "uncited_outside_final": "cited sources not among the final sources",
            "acquired_source_count": "papers admitted to the shared pool before filtering",
            "citation_hop.pool_depth_counts": "pool papers per hop depth (0 = search result)",
            "citation_hop.final_source_depth_counts": "final sources per hop depth after native filter/rank",
            "grounding_<judge>_claim_coverage_percent": "DeepScholar-bench claim coverage: sentences (>= 50 chars) supported by their citations together",
            "grounding_<judge>_cite_p_percent": "DeepScholar-bench Cite-P: per-sentence share of supporting citations (uncited sentence = 0), averaged",
            "grounding_<judge>_precision_among_cited_percent": "Cite-P over cited sentences only (diagnostic)",
            "cited_sentence_percent": "sentences (>= 50 chars) with at least one Markdown citation (diagnostic)",
        },
        "caveats": [
            ("Single question, single replicate" if not any("replicate_of" in r for r in runs) else
             "Single question; replicates share the bundle and temperature 0, so they differ only "
             "through serving and provider nondeterminism")
            + "; one rubric step moves coverage by 100/(4*items) points.",
            "Equal resource ceilings do not imply equal consumption; compare total_tokens.",
            "Local open-weight judges; not comparable to published GPT-judge scores.",
            "Structural citation counts do not establish factual citation support.",
            "Grounding judges check citations against each source's title and abstract only.",
        ],
    }
    if jobs:
        reference["jobs"] = job_rows
    (output / "REFERENCE.json").write_text(json.dumps(reference, indent=2) + "\n")
    table = markdown(runs, judges, grounding)
    if report:
        Path(report).write_text(
            f"<!-- Generated by experiments/deepscholar_quality/summarize_sweep.py from {sweep.name}; "
            "do not edit by hand. -->\n\n" + table)
    return reference, table


def _fmt(value, digits=0):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}" if isinstance(value, (int, float)) else str(value)


def markdown(runs, judges, grounding=None):
    shorts = [JUDGE_SHORT[m] for m in judges]
    gshorts = [JUDGE_SHORT[m] for m in (grounding or {})]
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
    events = [r for r in runs if r.get("relevance_filter_fallback") or r.get("coordinator_retries")]
    if events:
        lines += ["", "## Harness events", "",
                  "Coordinator replies retried with a sampled reply, and runs whose relevance filter "
                  "rejected the whole pool (the specialist-selected papers were kept instead).", "",
                  "| Arm | Retries (step: attempts, reasons) | Filter fallback (kept of pool) |", "|---|---|---|"]
        for row in events:
            retries = "; ".join(f"{r['retry']} r{r['round']}" + (f" h{r['hop_step']}" if r.get("hop_step") else "")
                                + f": {r['attempts']}, {'/'.join(r['reasons'])}" for r in row.get("coordinator_retries") or [])
            fb = row.get("relevance_filter_fallback")
            kept = f"{fb['kept']} of {fb['pool']}" if fb else "—"
            lines.append(f"| {row['arm']} | {retries or '—'} | {kept} |")
    hop_rows = [r for r in runs if "citation_hop" in r]
    if hop_rows:
        lines += ["", "## Citation-hop depth", "",
                  "| Arm | Max depth | Policy | Hops run | Deepest reached | Pool per depth | Final sources per depth | Stopped early |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in hop_rows:
            h = row["citation_hop"]
            fmt = lambda d: ", ".join(f"d{k}: {v}" for k, v in sorted((d or {}).items())) or "—"
            lines.append(f"| {row['arm']} | {h['max_hop_depth']} | {h.get('seed_policy', 'router')} | "
                         f"{h['hops_executed']} | {h['max_depth_reached']} | {fmt(h['pool_depth_counts'])} | "
                         f"{fmt(h['final_source_depth_counts'])} | {'yes' if h['stopped_early'] else 'no'} |")
    if gshorts:
        lines += ["", *grounding_table(runs, gshorts)]
    if any("replicate_of" in r for r in runs):
        lines += ["", *replicate_table(runs, shorts)]
        if gshorts:
            lines += ["", *grounding_replicate_table(runs, gshorts)]
    return "\n".join(lines) + "\n"


def _g(row, short, name):
    return row.get(f"grounding_{short.replace('-', '_')}_{name}")


def grounding_table(runs, gshorts):
    head = ["Arm", "Cited sentences (%)", "Citation pairs",
            *[f"{s} {label} (%)" for s in gshorts for label in ("claim coverage", "Cite-P")]]
    lines = ["## Citation grounding", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in runs:
        if row["status"] != "completed":
            continue
        cells = [row["arm"], _fmt(row.get("cited_sentence_percent"), 1), _fmt(row.get("citation_pairs")),
                 *[_fmt(_g(row, s, name), 2) for s in gshorts for name in ("claim_coverage_percent", "cite_p_percent")]]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def grounding_replicate_table(runs, gshorts):
    groups = {}
    for row in runs:
        groups.setdefault(row.get("replicate_of", row["arm"]), []).append(row)
    head = ["Arm", "Cited sentences (mean %)",
            *[f"{s} {label} (mean %)" for s in gshorts for label in ("claim coverage", "Cite-P")],
            f"{gshorts[0]} claim coverage range"]
    lines = ["## Grounding replicate means", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for arm, rows in groups.items():
        done = [r for r in rows if r["status"] == "completed"]
        first = [v for v in (_g(r, gshorts[0], "claim_coverage_percent") for r in done) if v is not None]
        cells = [arm, _fmt(_mean([r.get("cited_sentence_percent") for r in done]), 1),
                 *[_fmt(_mean([_g(r, s, name) for r in done]), 2)
                   for s in gshorts for name in ("claim_coverage_percent", "cite_p_percent")],
                 f"{min(first):.2f}–{max(first):.2f}" if first else "—"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def replicate_table(runs, shorts):
    """Per-arm means over completed replicates; the judge mean also shows its range."""
    groups = {}
    for row in runs:
        groups.setdefault(row.get("replicate_of", row["arm"]), []).append(row)
    head = ["Arm", "Completed", "Tokens (mean)", "Pool → final (mean)", "Final from hops (mean)",
            "Deepest reached", *[f"{s} (mean %)" for s in shorts], "Judge mean (%)", "Range across runs"]
    lines = ["## Replicate means", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for arm, rows in groups.items():
        done = [r for r in rows if r["status"] == "completed"]
        hops = [r["citation_hop"] for r in done if "citation_hop" in r]
        from_hops = [sum(v for k, v in (h.get("final_source_depth_counts") or {}).items() if k != "0")
                     for h in hops if h.get("hop_actions_budget")]
        per_run = [_mean([r.get(f"coverage_{s.replace('-', '_')}_percent") for s in shorts]) for r in done]
        per_run = [v for v in per_run if v is not None]
        cells = [arm, f"{len(done)}/{len(rows)}", _fmt(_mean([r.get("total_tokens") for r in done])),
                 f"{_fmt(_mean([r.get('acquired_source_count') for r in done]))} → "
                 f"{_fmt(_mean([r.get('final_source_count') for r in done]))}",
                 _fmt(_mean(from_hops), 1) if from_hops else "—",
                 ", ".join(str(h["max_depth_reached"]) for h in hops) or "—",
                 *[_fmt(_mean([r.get(f"coverage_{s.replace('-', '_')}_percent") for r in done]), 2) for s in shorts],
                 _fmt(_mean(per_run), 2),
                 f"{min(per_run):.2f}–{max(per_run):.2f}" if per_run else "—"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument("--jobs")
    parser.add_argument("--runs", help="space-separated run names (default: the seven v1-v3 arms)")
    args = parser.parse_args()
    _, table = summarize(args.sweep_dir, args.output, args.report, args.jobs,
                         args.runs.split() if args.runs else None)
    print(table)


if __name__ == "__main__":
    main()
