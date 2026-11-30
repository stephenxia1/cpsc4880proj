import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import (
    MatchedLimits, MatchedLedger, BudgetExhausted, GuardError,
)
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import run_guarded
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.comparison import run_pipeline, source_frame
from experiments.deepscholar_baseline.exports import export
from experiments.deepscholar_baseline.gateway import ModelGateway
from .test_end_to_end import ScriptedBackend, fixture_retrieval as arxiv_fixture, tokenizer

ROOT = Path(__file__).resolve().parents[3]


def fixture_retrieval(request):
    if request.url.host == "api.openalex.org":
        if "/https://doi.org/" in request.url.path:
            return httpx.Response(200, json={
                "id": "https://openalex.org/W1", "referenced_works": ["https://openalex.org/W2"],
            })
        return httpx.Response(200, json={"results": [
            {"doi": "https://doi.org/10.48550/arXiv.2001.00001", "title": "Opaque source 1"},
        ]})
    return arxiv_fixture(request)


class MatchedBackend(ScriptedBackend):
    def __init__(self):
        super().__init__()
        self.tokenize_calls = 0

    def __call__(self, request):
        if request.url.path == "/tokenize":
            self.tokenize_calls += 1
            body = json.loads(request.content)
            assert body["add_generation_prompt"] is True
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            return httpx.Response(200, json={"count": 100})
        response = super().__call__(request)
        if request.method != "POST":
            return response
        fmt = json.dumps(json.loads(request.content).get("response_format", {}))
        content = None
        if '"tasks"' in fmt:
            content = {"tasks": [
                {"workflow": "mechanism", "objective": "OPAQUE_MECHANISM"},
                {"workflow": "contrast", "objective": "OPAQUE_CONTRAST"},
            ]}
        elif '"source_ids"' in fmt:
            content = {"source_ids": [0], "summary": "OPAQUE_HANDOFF"}
        elif '"findings"' in fmt:
            content = {"findings": [{"source_id": 0, "mechanism": "OPAQUE_MECHANISM",
                                      "measured_outcome": "OPAQUE_OUTCOME",
                                      "supporting_quote": "Opaque fixture evidence."}]}
        if content is not None:
            data = response.json()
            data["choices"][0]["message"]["content"] = json.dumps(content)
            return httpx.Response(200, json=data)
        return response


@pytest.mark.parametrize("architecture", ["deepscholar", "simple", "mot", "mot_no_specialization"])
def test_all_arms_native_outputs_and_shared_budget(tmp_path, architecture):
    settings = Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{architecture}.yaml").read_text()))
    limits = MatchedLimits()
    backend = MatchedBackend()
    output = tmp_path / architecture
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, limits, ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert outcome["status"] == "completed", (output / "stats.json").read_text()
    resources = json.loads((output / "resources.json").read_text())
    assert resources["fatal"] is None
    assert resources["reported_tokens"] == resources["charged_tokens"] == len(backend.calls) * 120
    assert resources["charged_tokens"] <= limits.total_model_tokens
    assert resources["acquisition_queries"] <= 4
    assert resources["retrieval_calls"] <= (8 if architecture == "mot" else 4)
    assert backend.tokenize_calls >= len(backend.calls)
    assert outcome["global_budget_enforced"] is True
    assert (output / "intro.md").exists() and (output / "paper.csv").exists()
    exported = export(output, tmp_path / f"export-{architecture}")
    assert (exported / "outputs.jsonl").exists()
    metrics = json.loads((output / "profile-metrics.json").read_text())
    assert sum(s["model_calls"] for s in metrics["stages"]) == len(backend.calls)
    assert metrics["mode"] == "matched"
    audit = metrics["comparison_audit"]
    if architecture.startswith("mot"):
        executed = {a["executed_workflow"] for a in audit if "executed_workflow" in a}
        tools = {a["executed_tool"] for a in audit if "executed_tool" in a}
        assert executed == ({"broad"} if architecture.endswith("specialization") else
                            {"mechanism", "contrast"})
        assert tools == ({"arxiv_search"} if architecture.endswith("specialization") else
                         {"arxiv_search", "read_fulltext", "citation_hop"})
        assert resources["acquisition_queries"] == 4
    assert not any(a.get("fallback") for a in audit)


@pytest.mark.parametrize("architecture", ["deepscholar", "mot", "mot_no_specialization"])
def test_interrupted_filter_fails_instead_of_unranked_fallback(tmp_path, architecture):
    settings = replace(Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{architecture}.yaml").read_text())),
        max_tokens_per_call=100)
    limits = MatchedLimits(total_model_tokens=600, output_tokens=100,
                           synthesis_reserve_tokens=200)
    backend = MatchedBackend()
    output = tmp_path / architecture
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, limits, ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert outcome["status"] == "failed"
    assert not (output / "intro.md").exists()


def test_exact_reservation_uses_real_prompt_not_full_context():
    ledger = MatchedLedger(MatchedLimits(total_model_tokens=600, output_tokens=100,
                                         synthesis_reserve_tokens=200))
    def dispatch(allowance):
        assert allowance == 100
        return {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
    ledger.infer(100, dispatch, prompt_tokens=100)
    ledger.infer(100, dispatch, prompt_tokens=100)
    with pytest.raises(BudgetExhausted):
        ledger.infer(100, dispatch, prompt_tokens=100)
    assert ledger.fatal is None and ledger.charged_tokens == 240
    ledger.set_stage("synthesis")
    ledger.infer(100, dispatch, prompt_tokens=100)
    assert ledger.charged_tokens == 360


def test_concurrent_reservations_wait_for_refunds_without_overspending():
    ledger = MatchedLedger(MatchedLimits(total_model_tokens=700, output_tokens=100,
                                         synthesis_reserve_tokens=200))
    def call(_):
        def dispatch(allowance):
            time.sleep(.01)
            assert ledger.charged_tokens <= 500
            return {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
        try:
            ledger.infer(100, dispatch, prompt_tokens=100)
            return True
        except BudgetExhausted:
            return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        completed = list(pool.map(call, range(8)))
    assert sum(completed) == 3
    assert ledger.reported_tokens == ledger.charged_tokens == 360
    assert ledger.fatal is None


def test_failed_or_mismatched_usage_is_fatal_and_not_refunded():
    ledger = MatchedLedger(MatchedLimits())
    with pytest.raises(GuardError):
        ledger.infer(100, lambda _: {"usage": {
            "prompt_tokens": 101, "completion_tokens": 20, "total_tokens": 121,
        }}, prompt_tokens=100)
    assert ledger.fatal and ledger.charged_tokens == 200
    with pytest.raises(GuardError):
        ledger.infer(100, lambda _: pytest.fail("must not dispatch"), prompt_tokens=100)


def test_tokenization_failure_is_terminal_not_a_budget_handoff():
    ledger = MatchedLedger(MatchedLimits())
    def backend(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "fixture", "max_model_len": 40960},
            ]})
        assert request.url.path == "/tokenize"
        return httpx.Response(500)
    gate = ModelGateway(ledger, "http://127.0.0.1:9/v1", "fixture", "local",
        client=httpx.Client(transport=httpx.MockTransport(backend)))
    gate.verify_backend()
    ledger.exhausted = True
    with pytest.raises(GuardError):
        gate.complete({"model": "fixture", "messages": [{"role": "user", "content": "OPAQUE"}],
                       "max_tokens": 100})
    assert ledger.fatal == "Backend tokenization failed"
    assert ledger.model_calls == 0


def test_query_limit_is_nonfatal_and_cached_reads_are_not_searches():
    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(Request("fixture", "researchqa", "OPAQUE"), ledger,
        client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)))
    for _ in range(4):
        retrieval.search("ARXIV", "opaque_A", 50)
    retrieval.extract("ARXIV", "2001.00001")
    with pytest.raises(BudgetExhausted):
        retrieval.search("ARXIV", "opaque_A", 50)
    assert ledger.acquisition_queries == 4 and ledger.retrieval_calls == 5
    assert ledger.fatal is None


def test_synthesis_exhaustion_fails_without_modifying_sources():
    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(Request("fixture", "researchqa", "OPAQUE"), ledger,
        client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)))
    retrieval.search("ARXIV", "opaque_A", 50)
    retrieval.search("ARXIV", "opaque_B", 50)
    async def search(*args):
        return [], source_frame(retrieval), ""
    async def synthesize(topic, docs, background, configs):
        ledger.exhausted = True
        raise BudgetExhausted("fixture")
    async def report(*args):
        return "OFFLINE_REPORT"
    module = SimpleNamespace(search=search, filter=lambda c, d, t: d,
        generate_intro_section=synthesize, generate_final_report=report)
    with pytest.raises(BudgetExhausted):
        asyncio.run(run_pipeline(module, ledger, retrieval, [],
            topic="OPAQUE", end_date=None, configs=SimpleNamespace(final_max_results_count=30)))


@pytest.mark.parametrize("architecture", ["deepscholar", "simple", "mot", "mot_no_specialization"])
def test_provider_failure_never_becomes_a_budget_fallback(tmp_path, architecture):
    settings = Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{architecture}.yaml").read_text()))
    backend = MatchedBackend()
    output = tmp_path / architecture
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
         retrieval_client=httpx.Client(transport=httpx.MockTransport(
             lambda _: httpx.Response(429, headers={"Retry-After": "120"}))),
    ))
    assert outcome["status"] == "failed"
    resources = json.loads((output / "resources.json").read_text())
    assert resources["fatal"].startswith("Provider unavailable")
    assert not (output / "intro.md").exists()


def test_invalid_specialist_source_is_not_silently_accepted(tmp_path):
    class InvalidBackend(MatchedBackend):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/chat/completions"):
                fmt = json.dumps(json.loads(request.content).get("response_format", {}))
                if '"findings"' in fmt:
                    data = response.json()
                    data["choices"][0]["message"]["content"] = json.dumps({"findings": [{
                        "source_id": 9999, "mechanism": "OPAQUE", "measured_outcome": "OPAQUE",
                    }]})
                    return httpx.Response(200, json=data)
            return response
    settings = Settings(**yaml.safe_load(
        (ROOT / "configs/deepscholar_baseline/matched_mot.yaml").read_text()))
    output = tmp_path / "invalid"
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(InvalidBackend())),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(fixture_retrieval)),
    ))
    assert outcome["status"] == "failed"
    assert "unknown source" in outcome["error"]


def test_heterogeneous_tools_html_enrichment_and_pinning():
    """Verify full-text HTML extraction, citation hop, snippet enrichment, and pinning."""
    ledger = MatchedLedger(MatchedLimits())
    html = (
        "<html><head><title>Opaque source 1</title></head><body>"
        "<section><h2>Results and Comparison</h2><p>" + ("Empirical gain 18%. " * 10) + "</p></section>"
        "</body></html>"
    )
    def transport(req):
        if "/html/" in req.url.path:
            return httpx.Response(200, headers={"content-type": "text/html"}, text=html)
        return fixture_retrieval(req)
    retrieval = Retrieval(Request("fixture", "researchqa", "OPAQUE"), ledger,
                          client=httpx.Client(transport=httpx.MockTransport(transport)))
    retrieval.search("ARXIV", "opaque_A", 50)
    retrieval.search("ARXIV", "opaque_B", 50)
    hop = retrieval.citation_hop("http://arxiv.org/abs/2001.00002")
    assert len(hop) == 1
    full = retrieval.read_fulltext("http://arxiv.org/abs/2001.00001", ["http://arxiv.org/abs/2001.00002"])
    assert len(full) == 2
    original = {k: dict(v) for k, v in retrieval.sources.items()}
    assert not retrieval.record_finding("http://arxiv.org/abs/2001.00002", "Unsupported", "Made-up passage")
    assert not retrieval.record_finding("http://arxiv.org/abs/2001.00002", "Unsupported", "")
    assert retrieval.record_finding("http://arxiv.org/abs/2001.00002",
                                    "Pinned mechanism finding", "Opaque fixture evidence.")
    frame = source_frame(retrieval)
    assert "[Full-Text Evidence]" in frame.loc[frame["url"].str.endswith("00001"), "context"].iloc[0]
    assert not frame["snippet"].str.contains("Verified Note|Full-Text Evidence").any()
    assert retrieval.sources == original
    assert retrieval.findings == [{
        "source_url": "http://arxiv.org/abs/2001.00002",
        "claim": "Pinned mechanism finding", "quote": "Opaque fixture evidence.",
    }]
    retrieval.pinned_urls = ["http://arxiv.org/abs/2001.00002"]
    async def search(*args):
        return [], frame, "background"
    async def synth(topic, docs, background, configs):
        return "Narrative"
    async def rep(docs, cat, intro, configs):
        return intro
    module = SimpleNamespace(
        search=search, filter=lambda c, d, t: d.iloc[:1].copy(),
        generate_intro_section=synth, generate_final_report=rep,
    )
    _, docs, _ = asyncio.run(run_pipeline(
        module, ledger, retrieval, [], topic="OPAQUE", end_date=None,
        configs=SimpleNamespace(final_max_results_count=30),
    ))
    assert set(docs["url"]) == {"http://arxiv.org/abs/2001.00001", "http://arxiv.org/abs/2001.00002"}
