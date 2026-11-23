"""Pre-registered cross-question analysis of single-question sweeps (reports/hop-multiquestion-preregistration.md).

    python -m experiments.deepscholar_quality.aggregate_questions --output reports/sweeps/<study>.md \
        results/retained-<sweep-1> results/retained-<sweep-2> ...

Each retained folder is one question's REFERENCE.json (summarize_sweep.py). Per question, an
arm's score is the mean over its completed replicates. Comparisons are paired across
questions: exact two-sided Wilcoxon signed-rank test (zero differences dropped), Holm
correction over the primary tests only, and a bootstrap 95% interval for the mean paired
difference (questions resampled, 10,000 draws, seed 0).
"""
import argparse
from itertools import product
import json
from pathlib import Path
import random

COVERAGE_JUDGES = ("qwen3_8b", "phi4", "selene_llama31_8b", "mistral_small_24b")
METRICS = {
    # name: (label, primary)
    "coverage4": ("Rubric coverage, 4-judge mean", True),
    "claim_mistral": ("Claim coverage (Mistral-Small-24B)", True),
    "coverage3": ("Rubric coverage, 3 judges without Selene", False),
    "citep_mistral": ("Cite-P (Mistral-Small-24B)", False),
    "claim_phi4": ("Claim coverage (phi-4)", False),
    "cited_sentences": ("Sentences with a citation (%)", False),
    "final_from_hops": ("Final sources found by hopping", False),
    "tokens": ("Total tokens", False),
}
COMPARISONS = (
    ("mot_hop_d1", "mot", "hops instead of more searches"),
    ("mot_hop_d1", "mot_search1", "hops against a single search"),
    ("mot_hop_chain_d2", "mot_hop_d1", "forced depth-2 chain against router hops"),
)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def run_metrics(row):
    cov = [row.get(f"coverage_{j}_percent") for j in COVERAGE_JUDGES]
    hop = row.get("citation_hop") or {}
    depth = hop.get("final_source_depth_counts") or {}
    return {
        "coverage4": _mean(cov) if None not in cov else None,
        "coverage3": _mean([c for j, c in zip(COVERAGE_JUDGES, cov) if j != "selene_llama31_8b"])
        if None not in cov else None,
        "claim_mistral": row.get("grounding_mistral_small_24b_claim_coverage_percent"),
        "citep_mistral": row.get("grounding_mistral_small_24b_cite_p_percent"),
        "claim_phi4": row.get("grounding_phi4_claim_coverage_percent"),
        "cited_sentences": row.get("cited_sentence_percent"),
        "final_from_hops": sum(v for k, v in depth.items() if k != "0") if hop else 0,
        "tokens": row.get("total_tokens"),
    }


FAILED_AS_ZERO = {"coverage4": 0.0, "coverage3": 0.0, "claim_mistral": 0.0, "citep_mistral": 0.0,
                  "claim_phi4": 0.0, "cited_sentences": 0.0, "final_from_hops": 0}


def question_scores(reference, failed_as_zero=False):
    """{arm: {metric: mean over completed replicates}} for one question.

    failed_as_zero (exploratory, not pre-registered): a run that ran and failed to produce a
    report scores 0 on the quality metrics instead of being excluded."""
    groups = {}
    for row in reference["runs"]:
        if row.get("status") == "completed":
            groups.setdefault(row.get("replicate_of", row["arm"]), []).append(run_metrics(row))
        elif failed_as_zero and row.get("status") == "failed":
            groups.setdefault(row.get("replicate_of", row["arm"]), []).append(
                {**FAILED_AS_ZERO, "tokens": row.get("total_tokens")})
    return {arm: {m: _mean([r[m] for r in rows]) for m in METRICS} | {"replicates": len(rows)}
            for arm, rows in groups.items()}


def wilcoxon_exact(diffs):
    """Two-sided exact signed-rank p-value; zero differences dropped, tied ranks averaged."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    center = n * (n + 1) / 4
    observed = abs(sum(r for r, x in zip(ranks, d) if x > 0) - center)
    extreme = sum(1 for signs in product((0, 1), repeat=n)
                  if abs(sum(r for r, s in zip(ranks, signs) if s) - center) >= observed - 1e-9)
    return extreme / 2 ** n


def bootstrap_ci(diffs, draws=10_000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def failures(references):
    """Runs that ran and failed, per question and arm (reported whatever the analysis)."""
    out = {}
    for ref in references:
        for row in ref["runs"]:
            if row.get("status") == "failed":
                out.setdefault(ref.get("original_id") or ref["reference_id"], []).append(
                    {"run": row["arm"], "error": row.get("error")})
    return out


def analyze(references, failed_as_zero=False):
    questions = {ref.get("original_id") or ref["reference_id"]: question_scores(ref, failed_as_zero)
                 for ref in references}
    tests = []
    for a, b, meaning in COMPARISONS:
        for metric, (label, primary) in METRICS.items():
            pairs = [(q, s[a][metric] - s[b][metric]) for q, s in questions.items()
                     if a in s and b in s and s[a][metric] is not None and s[b][metric] is not None]
            diffs = [d for _, d in pairs]
            test = {"comparison": f"{a} − {b}", "meaning": meaning, "metric": metric, "label": label,
                    "primary": primary, "questions": len(diffs),
                    "mean_difference": _mean(diffs), "wins": sum(d > 0 for d in diffs),
                    "losses": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
                    "p_wilcoxon": wilcoxon_exact(diffs) if diffs else None,
                    "ci95": bootstrap_ci(diffs) if len(diffs) > 1 else None}
            tests.append(test)
    if not failed_as_zero:
        primary = [t for t in tests if t["primary"] and t["p_wilcoxon"] is not None]
        for t, p in zip(primary, holm([t["p_wilcoxon"] for t in primary])):
            t["p_holm"] = p
    return {"questions": questions, "tests": tests, "failures": failures(references),
            "failed_as_zero": failed_as_zero}


def _f(v, digits=2):
    return "—" if v is None else f"{v:,.{digits}f}"


def markdown(result):
    arms = sorted({arm for s in result["questions"].values() for arm in s})
    lines = []
    if result.get("failed_as_zero"):
        lines += ["# Exploratory: failed runs scored as zero", "",
                  "Not pre-registered. A run that ran but produced no report counts as 0 on the quality "
                  "metrics instead of being excluded. No multiple-comparison correction.", ""]
    elif result.get("failures"):
        lines += ["## Failed runs (excluded, as pre-registered)", "", "| Question | Run | Error |", "|---|---|---|"]
        for q, rows in result["failures"].items():
            lines += [f"| {q} | {r['run']} | {r['error']} |" for r in rows]
        lines.append("")
    for metric in ("coverage4", "claim_mistral", "tokens"):
        label = METRICS[metric][0]
        lines += [f"## {label}, per question (mean over replicates)", "",
                  "| Question | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for q, s in result["questions"].items():
            lines.append(f"| {q} | " + " | ".join(_f(s.get(a, {}).get(metric), 0 if metric == "tokens" else 2)
                                              for a in arms) + " |")
        lines.append("")
    lines += ["## Paired comparisons across questions", "",
              "Primary tests are Holm-corrected together; secondary tests are not corrected.", "",
              "| Comparison | Metric | Primary | Questions | Mean difference | 95% CI | Wins / losses / ties | Wilcoxon p | Holm p |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t in result["tests"]:
        digits = 0 if t["metric"] == "tokens" else 2
        ci = f"{_f(t['ci95'][0], digits)} to {_f(t['ci95'][1], digits)}" if t["ci95"] else "—"
        lines.append(f"| {t['comparison']} ({t['meaning']}) | {t['label']} | {'yes' if t['primary'] else 'no'} | "
                     f"{t['questions']} | {_f(t['mean_difference'], digits)} | {ci} | "
                     f"{t['wins']} / {t['losses']} / {t['ties']} | {_f(t['p_wilcoxon'], 4)} | "
                     f"{_f(t.get('p_holm'), 4)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("retained", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    references = [json.loads((p / "REFERENCE.json").read_text()) for p in args.retained]
    result = analyze(references)
    exploratory = analyze(references, failed_as_zero=True)
    names = ", ".join(p.name for p in args.retained)
    text = markdown(result) + "\n" + markdown(exploratory)
    args.output.write_text(f"<!-- Generated by experiments/deepscholar_quality/aggregate_questions.py from {names}; "
                           "do not edit by hand. -->\n\n" + text)
    if args.json:
        args.json.write_text(json.dumps({"preregistered": result, "exploratory_failed_as_zero": exploratory},
                                        indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
