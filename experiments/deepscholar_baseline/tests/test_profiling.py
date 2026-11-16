import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import Ledger, ObservationLimits
from experiments.deepscholar_baseline.integration import Settings, Request
from experiments.deepscholar_baseline.launch import load_limits
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from .test_end_to_end import ScriptedBackend, fixture_retrieval, tokenizer

ROOT = Path(__file__).resolve().parents[3]


def test_observation_counts_beyond_old_caps():
    ledger = Ledger(ObservationLimits(context_tokens=1000, output_tokens=100))
    for _ in range(100):
        ledger.retrieval("fixture")
        ledger.infer(100, lambda n: {"usage": {
            "prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100,
        }})
    assert ledger.model_calls == ledger.retrieval_calls == 100
    assert ledger.reported_tokens == 10000
    assert ledger.fatal is None
    assert ledger.snapshot()["shared_resource_caps_enforced"] is False


def test_profile_no_partial_hidden_caps():
    with pytest.raises(ValueError):
        ObservationLimits(context_tokens=1000, output_tokens=100, retrieval_calls=12)
    limits = load_limits(ROOT / "configs/deepscholar_baseline/profile_observation.yaml")
    assert limits.model_calls is limits.retrieval_calls is limits.total_model_tokens is None


def test_real_paper_profile_limits_and_stage_metrics(tmp_path):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_paper_profile.yaml").read_text()
    ))
    limits = load_limits(ROOT / "configs/deepscholar_baseline/profile_observation.yaml")
    backend = ScriptedBackend()
    requests = []
    def model(request):
        response = backend(request)
        if request.method == "POST" and '"queries"' in json.dumps(json.loads(request.content).get("response_format", {})):
            data = response.json()
            data["choices"][0]["message"]["content"] = json.dumps({
                "queries": ["opaque_A", "opaque_B", "SHOULD_NOT_SEARCH"],
            })
            return httpx.Response(200, json=data)
        return response
    def retrieval(request):
        assert request.url.params["max_results"] == "50"
        assert "SHOULD_NOT_SEARCH" not in str(request.url)
        requests.append(str(request.url))
        return fixture_retrieval(request)
    output = tmp_path / "profile"
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture"),
        settings, limits, ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays",
        output, tokenizer=tokenizer(), model_key="local", profile=True,
        model_client=httpx.Client(transport=httpx.MockTransport(model)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(retrieval)),
    ))
    assert result["status"] == "completed", (output / "stats.json").read_text()
    assert result["global_budget_enforced"] is False
    assert len(requests) == 4
    metrics = json.loads((output / "profile-metrics.json").read_text())
    resources = json.loads((output / "resources.json").read_text())
    assert {s["stage"] for s in metrics["stages"]} == {"search", "filter_rank", "synthesis", "report_assembly"}
    assert sum(s["model_calls"] for s in metrics["stages"]) == resources["model_calls"]
    assert sum(s["reported_tokens"] for s in metrics["stages"]) == resources["reported_tokens"]
    assert metrics["pipeline_elapsed_seconds"] > 0
    assert metrics["shared_resource_caps_enforced"] is False
