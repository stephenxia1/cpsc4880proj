"""When the native relevance filter rejects the whole pool, keep the specialist-selected papers.

In the matched-300k-hopq-*-v1 study the filter (Qwen3-8B, reasoning first) rejected every
pooled paper on whole questions, and those runs produced nothing.
"""
import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.comparison import specialist_fallback
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import run_guarded
from .test_citation_hop import HopBackend, chain_provider, run_hop_arm
from .test_comparison import MatchedBackend
from .test_end_to_end import fixture_retrieval, tokenizer

ROOT = Path(__file__).resolve().parents[3]
FILTER = "is the article relevant to the specific interests"


def rejecting(base):
    class RejectingFilter(base):
        """The native relevance filter answers False for every paper."""

        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/chat/completions") and FILTER in request.content.decode():
                data = response.json()
                data["choices"][0]["message"]["content"] = "Reasoning:\nRelated, not specific.\nAnswer: False"
                return httpx.Response(200, json=data)
            return response
    return RejectingFilter()


def run(tmp_path, architecture, backend):
    settings = Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{architecture}.yaml").read_text()))
    output = tmp_path / architecture
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    return outcome, output


@pytest.mark.parametrize("architecture", ["mot", "mot_hop_d1", "mot_search1"])
def test_rejected_pool_falls_back_to_specialist_selected_papers(tmp_path, architecture):
    if architecture.startswith("mot_hop"):
        outcome, output = run_hop_arm(tmp_path, f"matched_{architecture}.yaml",
                                      rejecting(HopBackend), chain_provider())
    else:
        outcome, output = run(tmp_path, architecture, rejecting(MatchedBackend))
    assert outcome["status"] == "completed", outcome["error"]
    audit = json.loads((output / "profile-metrics.json").read_text())["comparison_audit"]
    record = [a for a in audit if a.get("relevance_filter")]
    assert len(record) == 1 and record[0]["kept_instead"] == "specialist_selected"
    assert not any(a.get("fallback") for a in audit)  # not the budget fallback flag
    assert 0 < record[0]["kept"] <= record[0]["pool"]
    stats = json.loads((output / "stats.json").read_text())
    assert stats["relevance_filter_fallback"] == {"pool": record[0]["pool"], "kept": record[0]["kept"]}
    sources = json.loads((output / "sources.json").read_text())
    assert len(sources) == record[0]["kept"]
    resources = json.loads((output / "resources.json").read_text())
    assert resources["fatal"] is None and resources["acquisition_queries"] <= 4


def test_without_specialists_a_rejected_pool_still_fails(tmp_path):
    outcome, output = run(tmp_path, "deepscholar", rejecting(MatchedBackend))
    assert outcome["status"] == "failed"
    assert "No sources passed relevance filtering" in outcome["error"]


def test_a_passing_filter_never_uses_the_fallback(tmp_path):
    outcome, output = run(tmp_path, "mot", MatchedBackend())
    assert outcome["status"] == "completed"
    audit = json.loads((output / "profile-metrics.json").read_text())["comparison_audit"]
    assert not any(a.get("relevance_filter") for a in audit)
    assert "relevance_filter_fallback" not in json.loads((output / "stats.json").read_text())


def test_fallback_keeps_selection_order_and_the_source_limit():
    pool = pd.DataFrame({"url": [f"u{i}" for i in range(6)], "title": list("abcdef")})
    kept = specialist_fallback(pool, ["u4", "u1", "u4", "missing", "u0", "u5"], limit=3)
    assert kept["url"].tolist() == ["u4", "u1", "u0"]
    for selected in (None, [], ["missing"]):
        with pytest.raises(RuntimeError, match="No sources passed relevance filtering"):
            specialist_fallback(pool, selected, limit=3)
