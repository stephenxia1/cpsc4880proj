"""Network-denied integration tests; no datasets, models, or search APIs."""

import ast
import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import logging
import socket
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from experiments.deepscholar_baseline.integration import (
    Request, Settings, STAGES, build_configs, run_one, verify_upstream,
)
from experiments.deepscholar_baseline.cli import offline_smoke, preflight

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "third_party/deepscholar-bench"


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Network forbidden in offline baseline tests")
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


@pytest.fixture
def settings():
    return Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_recursive.yaml").read_text()
    ))


def extracted_upstream(name, relative, namespace):
    """Execute an actual upstream definition without importing heavy SDKs."""
    path = UPSTREAM / "deepscholar_base" / relative
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def test_upstream_pin_and_no_modifications():
    manifest = verify_upstream(UPSTREAM)
    assert manifest["python_sha256"]["deepscholar_base/deepscholar_base.py"]


def test_all_stages_have_explicit_same_backbone_and_limits(settings):
    calls = []
    def factory(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(**kwargs)
    configs = build_configs(settings, "fixture-key", factory, SimpleNamespace)
    assert len(calls) == 5
    for stage in STAGES:
        lm = getattr(configs, stage)
        assert lm.model == settings.model
        assert lm.api_base == settings.api_base
        assert lm.max_tokens == settings.max_tokens_per_call
        assert lm.api_key == "fixture-key"
    assert len({id(getattr(configs, s)) for s in STAGES}) == 4
    assert configs.use_agentic_search is False
    assert configs.max_search_retries == 1


def test_no_implicit_api_key(settings):
    with pytest.raises(ValueError):
        build_configs(settings, "", SimpleNamespace, SimpleNamespace)


@pytest.mark.parametrize("field,value", [
    ("search_mode", "unknown"), ("search_steps", 0),
    ("max_tokens_per_call", True), ("max_context_tokens", 1),
])
def test_invalid_config(settings, field, value):
    with pytest.raises(ValueError):
        Settings(**{**vars(settings), field: value})


def test_request_rejects_evaluation_fields_and_path_traversal():
    with pytest.raises(TypeError):
        Request.from_dict(dict(example_id="x", benchmark="researchqa", prompt="opaque", rubrics=[]))
    with pytest.raises(ValueError):
        Request("../x", "researchqa", "opaque")
    with pytest.raises(ValueError):
        Request("x", "deepscholar", "opaque")


def test_cutoff_forwarded_and_native_narrative_preserved(tmp_path):
    request = Request("x", "deepscholar", "opaque", "2025-01-02", 4)
    configs = object()
    async def pipeline(**kwargs):
        assert kwargs == dict(topic="opaque", configs=configs, end_date=datetime(2025, 1, 2))
        return "Full report with tables", pd.DataFrame([{
            "url": "https://arxiv.org/abs/2001.00001",
            "title": "Opaque", "snippet": "Fixture", "date": "2020-01-01",
        }]), {"intro_section": "Native linked narrative", "search_usage": {"tokens": 3}}
    out = tmp_path / "run"
    result = asyncio.run(run_one(request, configs, pipeline, out))
    assert result["status"] == "completed"
    assert (out / "intro.md").read_text() == "Native linked narrative"
    assert (out / "report.md").read_text() == "Full report with tables"
    assert json.loads((out / "sources.json").read_text())[0]["date"] == "2020-01-01"
    assert result["global_budget_enforced"] is False
    with pytest.raises(FileExistsError):
        asyncio.run(run_one(request, configs, pipeline, out))


@pytest.mark.parametrize("failure", ["swallowed", "raised", "empty", "no_intro"])
def test_failures_never_look_like_success(tmp_path, failure):
    async def pipeline(**kwargs):
        if failure == "raised":
            raise RuntimeError("fixture-key provider failure")
        docs = pd.DataFrame([dict(title="t", url="u", snippet="s")])
        stats = {"intro_section": "body"}
        if failure == "swallowed":
            stats["error"] = "fixture-key upstream failure"
        if failure == "empty":
            docs = docs.iloc[:0]
        if failure == "no_intro":
            stats = {}
        return "partial", docs, stats
    out = tmp_path / "run"
    result = asyncio.run(run_one(
        Request("x", "researchqa", "opaque"), None, pipeline, out, secrets=("fixture-key",)
    ))
    assert result["status"] == "failed"
    assert not (out / "intro.md").exists()
    for file in out.iterdir():
        assert "fixture-key" not in file.read_text()
    assert (out / "outcome.json").exists()


def test_offline_fixture_only(tmp_path):
    out = tmp_path / "fixture"
    assert asyncio.run(offline_smoke(out))["status"] == "completed"
    assert json.loads((out / "stats.json").read_text())["fixture_only"] is True


def test_preflight_never_claims_live_readiness(settings):
    result = preflight(UPSTREAM, settings)
    assert result["live_ready"] is False
    assert result["new_inference"] is False
    assert result["blockers"]


def test_actual_upstream_pipeline_order_and_io(tmp_path):
    """Run the actual upstream orchestrator with scripted stage boundaries."""
    events = []
    docs = pd.DataFrame([dict(title="t", url="u", snippet="s")])
    @dataclass
    class Usage:
        tokens: int = 0
        def __add__(self, other):
            return Usage(self.tokens + other.tokens)
    async def search(configs, topic, cutoff):
        events.append("search")
        return ["q"], docs, "background"
    def filter_(configs, frame, topic):
        events.append("filter")
        return frame
    async def intro(*args):
        events.append("intro")
        return "Native narrative"
    async def categorize(topic, body, frame, configs):
        events.append("categorize")
        return frame, None
    async def insights(frame, configs):
        events.append("insights")
        return frame
    async def final(*args):
        events.append("final")
        return "Native full report"
    namespace = {
        "pd": pd, "Any": object, "datetime": datetime, "Configs": SimpleNamespace,
        "asdict": __import__("dataclasses").asdict,
        "search": search, "filter": filter_, "generate_intro_section": intro,
        "categorize_references": categorize, "generate_insights": insights,
        "generate_final_report": final,
    }
    pipeline = extracted_upstream("deepscholar_base", "deepscholar_base.py", namespace)
    configs = SimpleNamespace(
        max_search_retries=1, logger=logging.getLogger("test"), categorize_references=True,
        generate_insights=True, log=lambda: {"api_key": "fixture-key"},
        **{s: SimpleNamespace(stats=Usage()) for s in STAGES},
    )
    configs.model_copy = lambda update: configs
    out = tmp_path / "native"
    result = asyncio.run(run_one(
        Request("x", "researchqa", "opaque"), configs, pipeline, out, secrets=("fixture-key",)
    ))
    assert result["status"] == "completed"
    assert events == ["search", "filter", "intro", "categorize", "insights", "final"]
    assert "fixture-key" not in (out / "stats.json").read_text()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Pinned upstream drops new URLs after first batch; not patched")
def test_upstream_agentic_merge_retains_new_sources():
    namespace = {
        "pd": pd, "dataclass": dataclass, "Configs": SimpleNamespace, "datetime": datetime,
    }
    cls = extracted_upstream("AgentContext", "search/agentic_search.py", namespace)
    ctx = cls(None, None, None, [])
    ctx.merge_papers_df(pd.DataFrame([dict(url="u1", snippet="old")]))
    ctx.merge_papers_df(pd.DataFrame([dict(url="u2", snippet="new")]))
    assert set(ctx.papers_df.url) == {"u1", "u2"}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Pinned upstream retains old duplicate rather than updated row")
def test_upstream_agentic_merge_updates_read_source():
    namespace = {
        "pd": pd, "dataclass": dataclass, "Configs": SimpleNamespace, "datetime": datetime,
    }
    cls = extracted_upstream("AgentContext", "search/agentic_search.py", namespace)
    ctx = cls(None, None, pd.DataFrame([dict(url="u1", snippet="abstract")]), [])
    ctx.merge_papers_df(pd.DataFrame([dict(url="u1", snippet="full text")]))
    assert ctx.papers_df.iloc[0].snippet == "full text"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Pinned recursive search overwrites previous round's source pool")
def test_upstream_recursive_search_retains_all_rounds():
    async def multiquery(*args):
        i = len(seen)
        seen.append(i)
        return [f"q{i}"], pd.DataFrame([dict(url=f"u{i}", snippet="fixture")])
    async def summary(*args, **kwargs):
        return "fixture background"
    seen = []
    namespace = {
        "pd": pd, "Configs": SimpleNamespace, "datetime": datetime,
        "_multiquery_search": multiquery, "generate_section_summary": summary,
        "WebSearchCorpus": SimpleNamespace(ARXIV="arxiv"),
        "arxiv_multiquery_system_prompt": "opaque",
        "background_summarization_instructions": "opaque",
    }
    fn = extracted_upstream("recursive_search", "search/recursive_search.py", namespace)
    config = SimpleNamespace(
        num_search_steps=2, enable_web_search=False,
        logger=logging.getLogger("test"), search_lm=None,
    )
    queries, docs, background = asyncio.run(fn(config, "opaque"))
    assert seen == [0, 1]
    assert set(docs.url) == {"u0", "u1"}
    assert queries == ["q0", "q1"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Pinned agentic model bridge omits configured max output tokens")
def test_upstream_agentic_bridge_forwards_output_limit():
    class Model:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
    namespace = {
        "Configs": SimpleNamespace, "LM": SimpleNamespace,
        "OpenAIResponsesModel": Model, "OpenAIChatCompletionsModel": Model,
        "ModelSettings": SimpleNamespace, "AsyncOpenAI": SimpleNamespace,
        "Reasoning": SimpleNamespace, "_is_responses_model": lambda *args: False,
    }
    fn = extracted_upstream("_lotus_lm_to_openai_lm", "search/agentic_search.py", namespace)
    config = SimpleNamespace(logger=logging.getLogger("test"))
    lm = SimpleNamespace(
        model="openai/Qwen/Qwen3-8B", max_tokens=1234,
        kwargs={"api_base": "http://127.0.0.1:30002/v1", "max_completion_tokens": 1234},
    )
    model, model_settings = fn(config, lm)
    assert getattr(model_settings, "max_tokens", None) == 1234
