"""Sweep summary over real (offline, scripted) run directories."""
import asyncio
import json
from pathlib import Path

import httpx
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.exports import export
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import run_guarded
from experiments.deepscholar_quality.summarize_sweep import summarize
from experiments.deepscholar_baseline.tests.test_citation_hop import HopBackend, chain_provider
from experiments.deepscholar_baseline.tests.test_comparison import MatchedBackend
from experiments.deepscholar_baseline.tests.test_end_to_end import tokenizer

ROOT = Path(__file__).resolve().parents[2]


def run(output, config, backend, provider):
    settings = Settings(**yaml.safe_load((ROOT / "configs/deepscholar_baseline" / config).read_text()))
    return asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="174539435612738909-s4"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(provider)), s2_key="k",
    ))


def test_summary_picks_completed_attempts_and_reports_depths(tmp_path):
    sweep = tmp_path / "matched-300k-hop-v1"
    sweep.mkdir()
    assert run(sweep / "mot-a1", "matched_mot.yaml", MatchedBackend(), chain_provider())["status"] == "completed"
    for depth in (1, 2):
        out = sweep / f"mot_hop_d{depth}-a1"
        assert run(out, f"matched_mot_hop_d{depth}.yaml", HopBackend(), chain_provider())["status"] == "completed"
    # A later failed attempt must not hide an earlier completed one.
    bad = sweep / "mot_hop_d2-a2"
    bad.mkdir()
    (bad / "outcome.json").write_text(json.dumps({"status": "failed", "error": "ProviderUnavailable"}))
    export(sweep / "mot_hop_d1-a1", sweep / "mot_hop_d1-a1-export")  # exports are ignored
    score = sweep / "score-microsoft__phi-4-a1"
    score.mkdir()
    (score / "summary.json").write_text(json.dumps({
        "status": "completed", "protocol": {"revision": "r", "rubric_sha256": "x"},
        "arms": {"mot": {"coverage_percent": 62.5}, "mot_hop_d1": {"coverage_percent": 68.75}}}))
    reference, table = summarize(sweep, tmp_path / "retained", tmp_path / "report.md")
    assert reference["total_model_token_ceiling"] == 300000 and reference["synthesis_reserve_tokens"] == 25000
    rows = {r["arm"]: r for r in reference["runs"]}
    assert rows["mot"]["status"] == "completed" and "citation_hop" not in rows["mot"]
    assert rows["deepscholar"]["status"] == "missing"
    assert rows["mot_hop_d2"]["status"] == "completed"
    assert rows["mot_hop_d2"]["result_directory"] == "mot_hop_d2-a1"
    hop = rows["mot_hop_d2"]["citation_hop"]
    assert (hop["max_hop_depth"], hop["hops_executed"], hop["max_depth_reached"]) == (2, 2, 2)
    assert hop["pool_depth_counts"] == {"0": 1, "1": 1, "2": 1}
    assert sum(hop["final_source_depth_counts"].values()) == rows["mot_hop_d2"]["final_source_count"]
    assert hop["citation_graph_keyed"] is True and hop["stopped_early"] is True
    assert rows["mot_hop_d1"]["coverage_phi4_percent"] == 68.75
    assert rows["mot"]["coverage_phi4_percent"] == 62.5
    assert rows["mot_hop_d1"]["acquisition_queries"] == 2
    assert rows["mot_hop_d1"]["total_tokens"] == rows["mot_hop_d1"]["prompt_tokens"] + rows["mot_hop_d1"]["completion_tokens"]
    assert (tmp_path / "retained/score-phi4-summary.json").exists()
    assert "| mot_hop_d2 | 2 | router | 2 | 2 | d0: 1, d1: 1, d2: 1 |" in table
    assert (tmp_path / "report.md").read_text().endswith(table)
    assert "Replicate means" not in table and "single replicate" in reference["caveats"][0]


def test_replicates_are_named_runs_with_a_per_arm_mean_table(tmp_path):
    sweep = tmp_path / "matched-300k-hop-depth-v2"
    sweep.mkdir()
    for k in (1, 2):
        out = sweep / f"mot_hop_chain_d2_r{k}-a1"
        assert run(out, "matched_mot_hop_chain_d2.yaml", HopBackend(), chain_provider())["status"] == "completed"
    assert run(sweep / "mot_search1_r1-a1", "matched_mot_search1.yaml", HopBackend(),
               chain_provider())["status"] == "completed"
    score = sweep / "score-microsoft__phi-4-a1"
    score.mkdir()
    (score / "summary.json").write_text(json.dumps({
        "status": "completed", "protocol": {"revision": "r", "rubric_sha256": "x"},
        "arms": {"mot_hop_chain_d2_r1": {"coverage_percent": 50.0},
                 "mot_hop_chain_d2_r2": {"coverage_percent": 75.0},
                 "mot_search1_r1": {"coverage_percent": 25.0}}}))
    names = ["mot_hop_chain_d2_r1", "mot_search1_r1", "mot_hop_chain_d2_r2", "mot_search1_r2"]
    reference, table = summarize(sweep, tmp_path / "retained", names=names)
    rows = {r["arm"]: r for r in reference["runs"]}
    assert list(rows) == names
    assert rows["mot_hop_chain_d2_r2"]["replicate_of"] == "mot_hop_chain_d2"
    assert rows["mot_hop_chain_d2_r2"]["citation_hop"]["seed_policy"] == "deepest"
    assert rows["mot_search1_r2"]["status"] == "missing"
    assert rows["mot_search1_r1"]["citation_hop"]["hops_executed"] == 0
    assert "| mot_hop_chain_d2_r1 | 2 | deepest |" in table
    assert "| mot_hop_chain_d2 | 2/2 |" in table and "| 62.50 | 62.50 | 50.00–75.00 |" in table
    assert "| mot_search1 | 1/2 |" in table and "| 25.00 | 25.00 | 25.00–25.00 |" in table
    assert "4 runs" in reference["scope"] and "replicates" in reference["caveats"][0]
    assert "Citation grounding" not in table and reference["grounding_judges"] == {}


def test_grounding_summaries_add_per_run_and_per_arm_tables(tmp_path):
    sweep = tmp_path / "matched-300k-hopq-v1"
    sweep.mkdir()
    for k in (1, 2):
        out = sweep / f"mot_search1_r{k}-a1"
        assert run(out, "matched_mot_search1.yaml", HopBackend(), chain_provider())["status"] == "completed"

    def grounding(model, values):
        folder = sweep / f"grounding-{model.replace('/', '__')}-a1"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({
            "status": "completed", "model_calls": 7, "unparsed_replies": 0,
            "protocol": {"revision": "r", "prompt_sha256": "p", "parser_sha256": "s"},
            "arms": {f"mot_search1_r{k}": {"claim_coverage_percent": c, "cite_p_percent": c / 2,
                                           "precision_among_cited_percent": c, "cited_sentence_percent": 80.0,
                                           "citation_pairs": 5} for k, c in values.items()}}))

    grounding("mistralai/Mistral-Small-24B-Instruct-2501", {1: 40.0, 2: 60.0})
    grounding("microsoft/phi-4", {1: 20.0, 2: 30.0})
    reference, table = summarize(sweep, tmp_path / "retained", names=["mot_search1_r1", "mot_search1_r2"])
    rows = {r["arm"]: r for r in reference["runs"]}
    assert rows["mot_search1_r2"]["grounding_mistral_small_24b_claim_coverage_percent"] == 60.0
    assert rows["mot_search1_r1"]["grounding_phi4_cite_p_percent"] == 10.0
    assert set(reference["grounding_judges"]) == {"mistralai/Mistral-Small-24B-Instruct-2501", "microsoft/phi-4"}
    assert (tmp_path / "retained/grounding-mistral-small-24b-summary.json").exists()
    assert "## Citation grounding" in table and "| mot_search1_r1 | 80.0 | 5 |" in table
    # Judge order follows JUDGE_SHORT: phi-4 before Mistral.
    assert "| mot_search1 | 80.0 | 25.00 | 12.50 | 50.00 | 25.00 | 20.00–30.00 |" in table


def test_retries_and_filter_fallbacks_are_reported(tmp_path):
    from experiments.deepscholar_baseline.tests.test_coordinator_retry import PlannerBackend, TRUNCATED
    from experiments.deepscholar_baseline.tests.test_filter_fallback import rejecting
    sweep = tmp_path / "matched-300k-hop-v1"
    sweep.mkdir()
    assert run(sweep / "mot-a1", "matched_mot.yaml", PlannerBackend([TRUNCATED]), chain_provider())["status"] == "completed"
    assert run(sweep / "mot_hop_d1-a1", "matched_mot_hop_d1.yaml", rejecting(HopBackend),
               chain_provider())["status"] == "completed"
    reference, table = summarize(sweep, tmp_path / "retained", tmp_path / "report.md")
    rows = {r["arm"]: r for r in reference["runs"]}
    assert rows["mot"]["coordinator_retries"] == [
        {"retry": "planner", "round": 1, "hop_step": None, "attempts": 2, "reasons": ["json_invalid"]}]
    assert rows["mot"]["relevance_filter_fallback"] is None
    fallback = rows["mot_hop_d1"]["relevance_filter_fallback"]
    assert fallback["kept"] > 0 and rows["mot_hop_d1"]["coordinator_retries"] == []
    assert rows["mot_hop_d1"]["filter_budget_fallback"] is False
    assert "## Harness events" in table
    assert "| mot | planner r1: 2, json_invalid | — |" in table
    assert f"| mot_hop_d1 | — | {fallback['kept']} of {fallback['pool']} |" in table
