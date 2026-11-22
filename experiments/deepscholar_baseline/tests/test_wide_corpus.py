"""Wide-corpus mode end to end: every arm searches (and hops through) Semantic Scholar."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.launch import freeze, sha
from experiments.deepscholar_baseline.runtime import run_guarded
from .test_citation_hop import HopBackend, WideProvider, s2_paper
from .test_end_to_end import tokenizer

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/deepscholar_baseline"
ARMS = ["deepscholar", "simple", "mot", "mot_no_specialization", "mot_hop_d1", "mot_hop_d2", "mot_hop_d3"]


def provider():
    """Search returns one journal paper; each paper cites the next one (a citation chain)."""
    chain = [s2_paper(f"{n:040d}", f"Paper {n}", f"Abstract {n}.", doi=f"10.1016/j.x.{n}") for n in range(1, 6)]
    return WideProvider([chain[0]], {chain[n]["paperId"]: [chain[n + 1]] for n in range(4)})


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_on_the_wide_corpus_without_touching_arxiv(tmp_path, arm):
    settings = Settings(**yaml.safe_load((CONFIGS / f"matched_wide_{arm}.yaml").read_text()))
    assert settings.corpus == "semantic_scholar"
    output = tmp_path / arm
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(HopBackend())),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(provider())), s2_key="k",
    ))
    assert outcome["status"] == "completed", (output / "stats.json").read_text()
    assert outcome["corpus"] == "semantic_scholar" and outcome["citation_graph_keyed"] is True
    sources = json.loads((output / "sources.json").read_text())
    assert sources and all(s["url"].startswith("https://doi.org/10.1016/") for s in sources)
    audit = json.loads((output / "retrieval-audit.json").read_text())
    assert all(a.get("provider") in (None, "semantic_scholar") for a in audit)
    if arm.startswith("mot_hop"):
        depth = int(arm[-1])
        summary = [a["hop_summary"] for a in json.loads((output / "profile-metrics.json").read_text())
                   ["comparison_audit"] if "hop_summary" in a][0]
        assert summary["max_depth_reached"] == depth
        assert summary["pool_depth_counts"] == {str(d): 1 for d in range(depth + 1)}


def test_wide_corpus_is_refused_for_deepscholar_bench(tmp_path):
    settings = Settings(**yaml.safe_load((CONFIGS / "matched_wide_mot.yaml").read_text()))
    outcome = None
    with pytest.raises(Exception, match="arXiv-only"):
        outcome = asyncio.run(run_guarded(
            Request("x", "deepscholar", "q", "2025-01-01", 0, blocked_urls=("https://arxiv.org/abs/2001.00009",)),
            settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
            ROOT / ".cache/deepscholar-overlays", tmp_path / "x", tokenizer=tokenizer(), model_key="local",
            model_client=httpx.Client(transport=httpx.MockTransport(HopBackend())),
            retrieval_client=httpx.Client(transport=httpx.MockTransport(provider())),
        ))
    assert outcome is None and not (tmp_path / "x").exists()


def test_frozen_wide_release_records_the_corpus(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(example_id="fixture", benchmark="researchqa",
                                      prompt="OPAQUE_OFFLINE", original_id="fixture")))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(dict(
        scope="approved_nonbiological_development", request_sha256=sha(request),
        existing_dataset_provenance="OFFLINE_FIXTURE_ONLY", approval_reference="OFFLINE_FIXTURE_ONLY")))
    contract = freeze(request, scope, CONFIGS / "matched_wide_mot_hop_d2.yaml",
                      CONFIGS / "matched_300k.yaml", tmp_path / "bundle")["comparison_contract"]
    assert contract["corpus"] == "semantic_scholar"
    assert contract["evidence_access"].startswith("Semantic Scholar papers with abstracts")
    assert contract["citation_hop"]["max_hop_depth"] == 2
