"""Cross-question analysis: exact Wilcoxon, Holm, per-question pairing over replicate means."""
import pytest
from scipy.stats import wilcoxon

from .aggregate_questions import analyze, bootstrap_ci, holm, markdown, wilcoxon_exact


@pytest.mark.parametrize("diffs", [[1, 2, 3, 4, 5, 6, 7, 8], [3, -1, 4, -1.5, 5, 9, 2.5, -6],
                                   [0.5, -2, 7, 1, -3, 4]])
def test_exact_wilcoxon_matches_scipy_without_ties(diffs):
    assert wilcoxon_exact(diffs) == pytest.approx(wilcoxon(diffs, method="exact").pvalue)


def test_wilcoxon_edge_cases():
    assert wilcoxon_exact([0, 0]) == 1.0
    assert wilcoxon_exact([1] * 8) == pytest.approx(2 / 256)  # the smallest p with 8 questions
    assert wilcoxon_exact([0, 1, 2]) == wilcoxon_exact([1, 2])  # zeros dropped


def test_holm_and_bootstrap():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert 1.0 <= low <= 2.5 <= high <= 4.0


def run(arm, k, cov, claim, tokens=100, status="completed", hops=None):
    row = {"arm": f"{arm}_r{k}", "replicate_of": arm, "status": status, "total_tokens": tokens,
           "grounding_mistral_small_24b_claim_coverage_percent": claim,
           **{f"coverage_{j}_percent": cov for j in ("qwen3_8b", "phi4", "selene_llama31_8b", "mistral_small_24b")}}
    if hops is not None:
        row["citation_hop"] = {"final_source_depth_counts": hops}
    return row


def reference(qid, shift):
    runs = []
    for k in (1, 2):
        runs += [run("mot", k, 50 + shift, 20), run("mot_search1", k, 40 + shift, 10, hops={"0": 3}),
                 run("mot_hop_d1", k, 52 + shift + k, 30 + k, hops={"0": 3, "1": 10}),
                 run("mot_hop_chain_d2", k, 52 + shift, 25, hops={"0": 3, "1": 2, "2": 5})]
    runs.append(run("mot", 3, 0, 0, status="failed"))  # failed replicates are ignored
    return {"reference_id": qid, "original_id": qid, "runs": runs}


def test_arms_are_paired_by_question_and_primary_tests_holm_corrected():
    result = analyze([reference(f"q{i}", i) for i in range(8)])
    scores = result["questions"]["q3"]
    assert scores["mot_hop_d1"]["coverage4"] == pytest.approx(55 + 1.5) and scores["mot"]["replicates"] == 2
    assert scores["mot_hop_d1"]["final_from_hops"] == 10 and scores["mot"]["final_from_hops"] == 0
    tests = {(t["comparison"], t["metric"]): t for t in result["tests"]}
    c1 = tests[("mot_hop_d1 − mot", "coverage4")]
    assert (c1["questions"], c1["wins"], c1["mean_difference"]) == (8, 8, pytest.approx(3.5))
    assert c1["p_wilcoxon"] == pytest.approx(2 / 256) and c1["p_holm"] == pytest.approx(min(1, 6 * 2 / 256))
    assert sum("p_holm" in t for t in result["tests"]) == 6
    assert "p_holm" not in tests[("mot_hop_d1 − mot", "coverage3")]
    assert tests[("mot_hop_chain_d2 − mot_hop_d1", "claim_mistral")]["mean_difference"] == pytest.approx(-6.5)
    text = markdown(result)
    assert "## Paired comparisons across questions" in text and "| q0 |" in text


def test_failed_runs_are_excluded_but_listed_and_scored_zero_only_in_the_exploratory_cut():
    refs = [reference(f"q{i}", i) for i in range(3)]
    for row in refs[0]["runs"]:
        if row["replicate_of"] == "mot" and row["status"] == "completed":
            row["status"], row["error"] = "failed", "RuntimeError: No sources passed relevance filtering"
    pre = analyze(refs)
    assert "mot" not in pre["questions"]["q0"]
    assert [r["run"] for r in pre["failures"]["q0"]] == ["mot_r1", "mot_r2", "mot_r3"]
    c1 = next(t for t in pre["tests"] if t["comparison"] == "mot_hop_d1 − mot" and t["metric"] == "coverage4")
    assert c1["questions"] == 2
    zero = analyze(refs, failed_as_zero=True)
    assert zero["questions"]["q0"]["mot"]["coverage4"] == 0.0 and zero["questions"]["q0"]["mot"]["replicates"] == 3
    assert not any("p_holm" in t for t in zero["tests"])
    text = markdown(pre) + markdown(zero)
    assert "## Failed runs (excluded, as pre-registered)" in text and "# Exploratory: failed runs scored as zero" in text
