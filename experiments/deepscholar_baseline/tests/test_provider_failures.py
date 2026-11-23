import asyncio
from dataclasses import replace
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import logging

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import GuardError, ProviderUnavailable, Ledger, Limits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.provider_preflight import probe, validate
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from .test_end_to_end import ScriptedBackend, tokenizer
from .test_guards import atom

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_provider_failure_latches_before_another_call(status):
    ledger = Ledger(Limits(262144, 64, 12, 40960, 4096))
    waits = []
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"), ledger,
        client=httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(status, headers={"Retry-After": "60"})
        )), sleep=waits.append)
    with pytest.raises(ProviderUnavailable):
        retrieval.search("ARXIV", "OPAQUE")
    with pytest.raises(GuardError):
        retrieval.search("ARXIV", "OPAQUE")
    with pytest.raises(GuardError):
        ledger.infer(10, lambda n: pytest.fail("must not dispatch"))
    # A 429 is retried after a bounded backoff (Retry-After capped at a minute); others stop at once.
    assert ledger.retrieval_calls == (6 if status == 429 else 1)
    assert waits == ([60.0] * 5 if status == 429 else [])
    assert ledger.model_calls == 0
    assert retrieval.audit[0]["status"] == status
    assert retrieval.audit[0]["retry_after_seconds"] == 60


def test_arxiv_timeouts_retry_with_bounded_backoff_then_are_terminal():
    def fail(request):
        raise httpx.ReadTimeout("fixture", request=request)
    ledger, waits = Ledger(Limits(262144, 64, 12, 40960, 4096)), []
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"), ledger,
                          client=httpx.Client(transport=httpx.MockTransport(fail)),
                          sleep=waits.append)
    with pytest.raises(ProviderUnavailable):
        retrieval.search("ARXIV", "OPAQUE")
    assert retrieval.audit[0]["error_type"] == "ReadTimeout"
    assert [a["will_retry"] for a in retrieval.audit] == [True] * 6 + [False]
    assert waits == [3.0, 15.0, 30.0, 60.0, 60.0, 60.0]
    assert ledger.retrieval_calls == 7
    assert ledger.fatal


def test_arxiv_timeouts_and_429s_share_one_backoff():
    answers = iter(["timeout", 429, "timeout", 429, 429, 429, 429])
    waits = []
    def respond(request):
        answer = next(answers)
        if answer == "timeout":
            raise httpx.ReadTimeout("fixture", request=request)
        return httpx.Response(answer)
    ledger = Ledger(Limits(262144, 64, 12, 40960, 4096))
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"), ledger,
                          client=httpx.Client(transport=httpx.MockTransport(respond)), sleep=waits.append)
    with pytest.raises(ProviderUnavailable):
        retrieval.search("ARXIV", "OPAQUE")
    assert waits == [3.0, 15.0, 30.0, 60.0, 60.0, 60.0] and ledger.retrieval_calls == 7


def test_citation_graph_timeout_still_retries_once():
    def respond(request):
        if request.url.host == "api.semanticscholar.org":
            raise httpx.ReadTimeout("fixture", request=request)
        return httpx.Response(200, content=atom([]))
    ledger, waits = Ledger(Limits(262144, 64, 12, 40960, 4096)), []
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"), ledger,
                          client=httpx.Client(transport=httpx.MockTransport(respond)), sleep=waits.append)
    with pytest.raises(ProviderUnavailable):
        retrieval._get("https://api.semanticscholar.org/graph/v1/paper/arXiv:2001.00001/references")
    assert waits == [3.0] and ledger.retrieval_calls == 2


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectTimeout])
def test_timeout_retry_recovers_and_is_paced(error):
    calls, waits = [], []
    def response(request):
        calls.append(request)
        if len(calls) == 1:
            raise error("fixture", request=request)
        return httpx.Response(200, content=atom([]))
    ledger = Ledger(Limits(262144, 64, 12, 40960, 4096))
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"), ledger,
        client=httpx.Client(transport=httpx.MockTransport(response)), sleep=waits.append)
    retrieval.search("ARXIV", "OPAQUE", 50)
    assert ledger.retrieval_calls == 2
    assert ledger.fatal is None
    assert waits == [3.0]
    assert str(calls[0].url) == str(calls[1].url)


def test_preflight_retry_accounting_and_real_search_size(tmp_path):
    calls = []
    def response(request):
        assert request.url.params["max_results"] == "50"
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("fixture", request=request)
        return httpx.Response(200, content=atom([]))
    limits = Limits(262144, 64, 12, 40960, 4096)
    state = probe(Request("fixture", "researchqa", "OPAQUE"), limits, "OPAQUE",
        tmp_path / "probe.json", bundle_digest="release",
        client=httpx.Client(transport=httpx.MockTransport(response)))
    validate(state, limits, "release")
    assert state["resources"]["retrieval_calls"] == 2


def test_batch_requests_are_paced_without_wall_clock_sleep():
    now = [0.0]
    waits, starts = [], []
    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds
    def response(request):
        starts.append(now[0])
        now[0] += .25
        return httpx.Response(200, content=atom([]))
    retrieval = Retrieval(Request("x", "researchqa", "OPAQUE"),
        Ledger(Limits(262144, 64, 12, 40960, 4096)),
        client=httpx.Client(transport=httpx.MockTransport(response)),
        arxiv_interval=3, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        retrieval.search("ARXIV", "OPAQUE")
    assert waits == [3, 3]
    assert starts == [0, 3.25, 6.5]


def test_empty_pool_query_error_does_not_raise_len_none(monkeypatch):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    agent = importlib.import_module("deepscholar_base.search.agentic_search")
    def fail(*a, **kw):
        raise ValueError("offline invalid-query fixture")
    monkeypatch.setattr(agent, "web_search", fail)
    context = agent.AgentContext(SimpleNamespace(logger=logging.getLogger("test")), None, None, [])
    context.configs.per_query_max_search_results_count = 3
    reply = asyncio.run(agent._search(SimpleNamespace(context=context), agent.ToolTypes.ARXIV, ["OPAQUE"]))
    assert "offline invalid-query fixture" in reply
    assert context.papers_df is None


@pytest.mark.parametrize("mode", ["agentic", "recursive"])
def test_real_pipeline_provider_failure_stops_before_second_model_call(tmp_path, mode):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    settings = replace(Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/qwen3_8b_agentic.yaml").read_text()
    )), search_mode=mode)
    backend = ScriptedBackend()
    def batched_backend(request):
        response = backend(request)
        if request.method == "POST":
            body = response.json()
            for choice in body.get("choices", []):
                for tool in choice.get("message", {}).get("tool_calls") or []:
                    if tool["function"]["name"] == "search_arxiv":
                        tool["function"]["arguments"] = json.dumps({"queries": ["OPAQUE"] * 5})
            return httpx.Response(200, json=body)
        return response
    output = tmp_path / "run"
    result = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, Limits(262144, 64, 12, 40960, 4096),
        ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays", output,
        tokenizer=tokenizer(), model_key="local",
        model_client=httpx.Client(transport=httpx.MockTransport(batched_backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(503, headers={"Retry-After": "60"})
        )),
    ))
    assert result["status"] == "failed"
    assert len(backend.calls) == 1
    resources = json.loads((output / "resources.json").read_text())
    assert resources["retrieval_calls"] == 1
    assert resources["model_calls"] == 1
    assert resources["fatal"].startswith("Provider unavailable")
    assert not (output / "intro.md").exists()


def test_preflight_records_failure_and_rejects_execution(tmp_path):
    limits = Limits(262144, 64, 12, 40960, 4096)
    state = probe(Request("fixture", "researchqa", "OPAQUE"), limits, "OPAQUE",
        tmp_path / "probe.json", bundle_digest="release",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    assert state["status"] == "failed"
    assert state["resources"]["retrieval_calls"] == 1
    assert state["resources"]["model_calls"] == 0
    with pytest.raises(GuardError):
        validate(state, limits, "release")


def test_successful_preflight_is_charged_not_reset(tmp_path):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    from .test_end_to_end import fixture_retrieval
    limits = Limits(262144, 64, 12, 40960, 4096)
    request = Request("fixture", "researchqa", "OPAQUE", original_id="fixture")
    state = probe(request, limits, "OPAQUE", tmp_path / "probe.json", bundle_digest="release",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=atom([])))))
    validate(state, limits, "release")
    backend = ScriptedBackend()
    settings = Settings(**yaml.safe_load((ROOT / "configs/deepscholar_baseline/qwen3_8b_agentic.yaml").read_text()))
    output = tmp_path / "run"
    result = asyncio.run(run_guarded(
        request, settings, limits, ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output,
        tokenizer=tokenizer(), model_key="local", provider_preflight=state,
        model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert result["status"] == "completed"
    assert json.loads((output / "resources.json").read_text())["retrieval_calls"] == 4
