import asyncio
import json

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import run_guarded
from experiments.deepscholar_baseline.tool_search import action_schema
from pydantic import ValidationError
from .test_comparison import ROOT, MatchedBackend, fixture_retrieval
from .test_end_to_end import tokenizer


class ToolBackend(MatchedBackend):
    def __init__(self, invalid=None):
        super().__init__()
        self.invalid = invalid

    def __call__(self, request):
        response = super().__call__(request)
        if request.method != "POST" or request.url.path == "/tokenize":
            return response
        body = json.loads(request.content)
        if '"evidence_gap"' not in json.dumps(body.get("response_format", {})):
            return response
        payload = json.loads(body["messages"][-1]["content"])
        step = payload["step"]
        tool = payload["allowed_tools"][0]
        if len(payload["allowed_tools"]) > 1:
            tool = ("arxiv_search", "arxiv_search", "citation_hop", "read_fulltext")[step - 1]
        action = {
            "tool": tool, "evidence_gap": "Fixture evidence gap",
            "query": f"opaque_{chr(64 + step)}" if tool == "arxiv_search" else "",
            "seed_url": payload["sources"][0]["url"] if tool != "arxiv_search" else "",
        }
        if self.invalid == "tool":
            action["tool"] = "read_fulltext"
        if self.invalid == "seed" and tool != "arxiv_search":
            action["seed_url"] = "https://arxiv.org/abs/9999.99999"
        if self.invalid == "repeat":
            action["query"] = "opaque_A"
        data = response.json()
        data["choices"][0]["message"]["content"] = json.dumps(action)
        return httpx.Response(200, json=data)


def transport(request):
    if "/html/" in request.url.path:
        return httpx.Response(200, text=(
            "<section><h2>Results</h2><p>" + "Source passage. " * 30 + "</p></section>"
        ), headers={"content-type": "text/html"})
    return fixture_retrieval(request)


@pytest.mark.parametrize("mode", ["tools_adaptive", "tools_keyword", "tools_fixed"])
def test_tool_only_arms_native_pipeline(tmp_path, mode):
    settings = Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{mode}.yaml").read_text()))
    output = tmp_path / mode
    backend = ToolBackend()
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
    ))
    assert result["status"] == "completed", result
    audit = json.loads((output / "profile-metrics.json").read_text())["comparison_audit"]
    tools = [entry["executed_tool"] for entry in audit]
    assert tools == (["arxiv_search"] * 4 if mode == "tools_keyword" else
                     ["arxiv_search", "arxiv_search", "citation_hop", "read_fulltext"])
    resources = json.loads((output / "resources.json").read_text())
    assert resources["acquisition_queries"] == 4 and resources["fatal"] is None
    assert json.loads((output / "source-findings.json").read_text()) == []
    assert not any("executed_workflow" in entry for entry in audit)
    assert not any('"tasks"' in json.dumps(call.get("response_format", {})) for call in backend.calls)
    sources = json.loads((output / "sources.json").read_text())
    assert all("Verified Note" not in row["snippet"] for row in sources)
    if mode != "tools_keyword":
        assert any("Full-Text Evidence" in row["context"] for row in sources)
        assert all("Full-Text Evidence" not in row["snippet"] for row in sources)


@pytest.mark.parametrize("invalid", ["tool", "seed"])
def test_invalid_tool_or_seed_fails_without_substitution(tmp_path, invalid):
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/matched_tools_adaptive.yaml").read_text()))
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", tmp_path / invalid, tokenizer=tokenizer(),
        model_key="local",
        model_client=httpx.Client(transport=httpx.MockTransport(ToolBackend(invalid))),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
    ))
    assert result["status"] == "failed"
    assert any(text in result["error"] for text in
               (("disallowed tool", "Input should be") if invalid == "tool" else ("exact admitted seed",)))


def test_repeated_query_finishes_with_existing_evidence(tmp_path):
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/matched_tools_keyword.yaml").read_text()))
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", tmp_path / "repeat", tokenizer=tokenizer(),
        model_key="local",
        model_client=httpx.Client(transport=httpx.MockTransport(ToolBackend("repeat"))),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
    ))
    assert result["status"] == "completed", result
    metrics = json.loads((tmp_path / "repeat/profile-metrics.json").read_text())
    assert metrics["comparison_audit"][-1]["handoff"] == "repeated_action"
    resources = json.loads((tmp_path / "repeat/resources.json").read_text())
    assert resources["acquisition_queries"] == 1 and resources["fatal"] is None


def test_keyword_and_fixed_tools_are_schema_constrained():
    for allowed, invalid in [(["arxiv_search"], "read_fulltext"),
                             (["citation_hop"], "arxiv_search")]:
        with pytest.raises(ValidationError):
            action_schema(allowed)(tool=invalid, evidence_gap="Gap", query="", seed_url="")
