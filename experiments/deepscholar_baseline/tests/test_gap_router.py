import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
import yaml
from pydantic import ValidationError

from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.gap_router import (
    GapDecision, choose, decision_schema, passage_catalog,
)
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.runtime import run_guarded
from .test_comparison import MatchedBackend, ROOT
from .test_end_to_end import tokenizer
from .test_tool_search import transport


class GapBackend(MatchedBackend):
    def __call__(self, request):
        response = super().__call__(request)
        if request.method != "POST" or request.url.path == "/tokenize":
            return response
        body = json.loads(request.content)
        fmt = json.dumps(body.get("response_format", {}))
        content = None
        if '"needs"' in fmt:
            content = {"needs": ["Direct comparison", "Operating limits", "Energy cost"]}
        elif '"coverage"' in fmt:
            payload = json.loads(body["messages"][-1]["content"])
            step = payload["step"]
            tool = ("arxiv_search", "read_fulltext", "stop")[min(step - 1, 2)]
            seed = payload["sources"][0]["url"] if payload["sources"] else ""
            pid = payload["sources"][0]["passages"][0]["passage_id"] if seed else ""
            if step == 3:
                assert payload["prior_actions"][-1]["new_excerpt_chars"] > 0
                assert any("Source passage." in p["text"] for p in payload["sources"][0]["passages"]
                           if p["kind"] == "fulltext")
            action = {
                "tool": tool, "evidence_gap": "Direct comparison missing",
                "gap_id": "all" if step == 3 else "N1", "expected_information": "Direct comparison",
                "coverage": [] if step == 1 else [{
                    "gap_id": "N1", "status": "partial", "passage_id": pid,
                }],
            }
            if step == 1:
                action["query"] = "opaque_A"
            elif step == 2:
                action.update(passage_id=pid)
            content = {"action": action}
        if content is not None:
            data = response.json()
            data["choices"][0]["message"]["content"] = json.dumps(content)
            return httpx.Response(200, json=data)
        return response


def test_gap_router_reads_with_feedback_then_stops_using_native_pipeline(tmp_path):
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/matched_tools_gap.yaml").read_text()))
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", tmp_path / "run", tokenizer=tokenizer(),
        model_key="local",
        model_client=httpx.Client(transport=httpx.MockTransport(GapBackend())),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
    ))
    assert result["status"] == "completed", result
    path = tmp_path / "run"
    audit = json.loads((path / "profile-metrics.json").read_text())["comparison_audit"]
    assert audit[0]["needs"]["N1"]["status"] == "missing"
    assert audit[-1]["handoff"] == "router_stop"
    assert audit[-1]["evidence_needs"]["N1"]["status"] == "partial"
    assert json.loads((path / "resources.json").read_text())["acquisition_queries"] == 2
    assert json.loads((path / "source-findings.json").read_text()) == []


@pytest.mark.parametrize("invalid_id", [False, True])
def test_seed_rejections_and_unsupported_coverage(invalid_id):
    retrieval = Retrieval(Request("fixture", "researchqa", "OPAQUE"),
                          MatchedLedger(MatchedLimits()),
                          client=httpx.Client(transport=httpx.MockTransport(transport)))
    url = "https://arxiv.org/abs/2001.00001"
    retrieval._admit(dict(url=url, title="Fixture", snippet="Original abstract.", date="2020-01-01"))
    sources = [dict(url=url, title="Fixture", abstract="Original abstract.", fulltext_available=False)]
    _, passages = passage_catalog(sources)
    pid = next(iter(passages))
    decision = GapDecision(action=dict(
        tool="read_fulltext", passage_id="invented" if invalid_id else pid,
        evidence_gap="Missing comparison", gap_id="N1",
        expected_information="",
        coverage=[{
            "gap_id": "N1", "status": "covered", "passage_id": "invented",
        }],
    ))
    configs = SimpleNamespace(search_lm=SimpleNamespace(get_completion=lambda *a, **kw: decision))
    needs = {"N1": {"need": "Comparison", "status": "missing"}}
    payload = dict(sources=sources, allowed_tools=["arxiv_search", "read_fulltext"], prior_actions=[])
    if invalid_id:
        with pytest.raises(ValueError, match="Unknown source passage"):
            choose(configs, payload, needs, retrieval)
    else:
        _, rejection = choose(configs, payload, needs, retrieval)
        assert rejection == "missing_expected_information"
    assert needs["N1"]["status"] == "missing"
    assert retrieval.ledger.retrieval_calls == 0


def test_search_schema_cannot_request_a_seed_and_normalizes_only_executable_fields():
    context = dict(evidence_gap="Missing comparison", gap_id="N1",
                   expected_information="Direct evidence", coverage=[])
    search = dict(tool="arxiv_search", query="battery forced natural air comparison", **context)
    with pytest.raises(ValidationError):
        GapDecision(action={**search, "seed_url": "https://arxiv.org/abs/2203.04567"})
    schema = GapDecision.model_json_schema()
    assert "seed_url" not in schema["$defs"]["SearchDecision"]["properties"]
    assert "query" not in schema["$defs"]["SeedDecision"]["properties"]
    assert "query" not in schema["$defs"]["StopDecision"]["properties"]
    retrieval = SimpleNamespace(sources={}, fulltext={})
    decision = GapDecision(action=search)
    configs = SimpleNamespace(search_lm=SimpleNamespace(get_completion=lambda *a, **kw: decision))
    action, rejection = choose(configs, dict(sources=[], allowed_tools=["arxiv_search"],
                                            prior_actions=[]), {"N1": {"status": "missing"}}, retrieval)
    assert action.tool == "arxiv_search" and action.query == search["query"]
    assert action.seed_url == "" and rejection is None


def test_passage_ids_are_stable_and_attempted_tool_seeds_are_excluded_from_schema():
    sources = [dict(url="https://arxiv.org/abs/2001.00001", title="Fixture",
                    abstract="Original text, with punctuation.", fulltext_available=False)]
    catalog, passages = passage_catalog(sources)
    assert passage_catalog(sources)[1] == passages
    pid = next(iter(passages))
    assert catalog[0]["passages"][0]["text"] == sources[0]["abstract"]
    history = [dict(signature=("read_fulltext", "arxiv.org/abs/2001.00001"))]
    schema = decision_schema(["arxiv_search", "citation_hop", "read_fulltext", "stop"],
                             passages, history)
    context = dict(evidence_gap="Gap", gap_id="N1", expected_information="Evidence", coverage=[])
    with pytest.raises(ValidationError):
        schema(action=dict(tool="read_fulltext", passage_id=pid, **context))
    assert schema(action=dict(tool="citation_hop", passage_id=pid, **context)).action.tool == "citation_hop"
