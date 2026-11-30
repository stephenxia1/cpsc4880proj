import asyncio
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

from experiments.deepscholar_baseline.budget import GuardError, Ledger, Limits
from experiments.deepscholar_baseline.gateway import ModelGateway
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.overlay import materialize
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.runtime import load_runtime

ROOT = Path(__file__).resolve().parents[3]


def limits(**overrides):
    return Limits(**dict(total_model_tokens=10000, model_calls=8, retrieval_calls=8,
                         context_tokens=1000, output_tokens=100, **overrides))


def usage(p=10, c=5):
    return {"usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p+c}}


def test_shared_budget_refunds_only_verified_usage():
    ledger = Ledger(limits())
    ledger.infer(100, lambda n: usage())
    ledger.infer(100, lambda n: usage(20, 10))
    assert ledger.charged_tokens == 45
    assert ledger.model_calls == 2


@pytest.mark.parametrize("response", [{}, {"usage": {}}, usage(2000), usage(10, 101),
                                     {"usage": {"prompt_tokens": True, "completion_tokens": 1}}])
def test_unverifiable_usage_charges_full_and_latches(response):
    ledger = Ledger(limits())
    with pytest.raises(GuardError):
        ledger.infer(100, lambda n: response)
    assert ledger.charged_tokens == 1100
    with pytest.raises(GuardError):
        ledger.infer(100, lambda n: pytest.fail("must not dispatch"))
    assert ledger.model_calls == 1


def test_failed_dispatch_is_not_free():
    ledger = Ledger(limits())
    with pytest.raises(GuardError):
        ledger.infer(100, lambda n: (_ for _ in ()).throw(TimeoutError()))
    assert ledger.charged_tokens == 1100


def test_reservation_and_call_limit_prevent_dispatch():
    ledger = Ledger(Limits(1100, 1, 1, 1000, 100))
    ledger.infer(100, lambda n: usage())
    with pytest.raises(GuardError):
        ledger.infer(100, lambda n: pytest.fail("must not dispatch"))
    assert ledger.charged_tokens <= 1100


def test_each_retrieval_attempt_counts():
    ledger = Ledger(Limits(1100, 1, 1, 1000, 100))
    ledger.retrieval("first")
    with pytest.raises(GuardError):
        ledger.retrieval("retry")
    assert ledger.retrieval_calls == 1


def test_gateway_requires_backend_context_and_caps_output():
    seen = []
    def backend(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [dict(id="fixture", max_model_len=1000)]})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=usage())
    client = httpx.Client(transport=httpx.MockTransport(backend))
    gate = ModelGateway(Ledger(limits()), "http://127.0.0.1:9/v1", "openai/fixture", "key", client=client)
    body = dict(model="openai/fixture", messages=[dict(role="user", content="opaque")], max_tokens=99999)
    with pytest.raises(GuardError):
        gate.complete(body)
    gate.verify_backend()
    gate.complete(body)
    assert seen[0]["model"] == "fixture"
    assert seen[0]["max_tokens"] == 100
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    for invalid in [dict(stream=True), dict(n=2), dict(model="other")]:
        with pytest.raises(GuardError):
            gate.complete({**body, **invalid})


@pytest.mark.parametrize("url", [
    "https://api.openai.com/v1", "http://example.com/v1", "http://127.0.0.1:9/v2",
    "http://user:pass@127.0.0.1/v1",
])
def test_gateway_cannot_silently_use_hosted_endpoint(url):
    with pytest.raises(ValueError):
        ModelGateway(Ledger(limits()), url, "fixture", "key")


def atom(rows):
    from xml.sax.saxutils import escape
    body = "".join(
        "<entry>" + "".join(f"<{k}>{escape(v)}</{k}>" for k, v in row.items()) + "</entry>"
        for row in rows
    )
    return ('<feed xmlns="http://www.w3.org/2005/Atom">' + body + "</feed>").encode()


def test_arxiv_cutoff_blocked_sources_and_read_admission():
    rows = [
        dict(id="http://arxiv.org/abs/2001.00001", title="Allowed", summary="fixture", published="2020-01-01T00:00:00Z"),
        dict(id="http://arxiv.org/abs/2501.00001", title="Too new", summary="fixture", published="2025-01-02T00:00:00Z"),
        dict(id="http://arxiv.org/abs/2001.00002", title="Blocked", summary="fixture", published="2020-01-01T00:00:00Z"),
    ]
    def backend(request):
        if "search_query" in request.url.params:
            assert request.url.params["search_query"] == (
                "(opaque) AND submittedDate:[199101010000 TO 202501020000]"
            )
        return httpx.Response(200, content=atom(rows))
    client = httpx.Client(transport=httpx.MockTransport(backend))
    request = Request("x", "deepscholar", "opaque", "2025-01-02", 0,
                      blocked_urls=("https://arxiv.org/abs/2001.00002",))
    ledger = Ledger(limits())
    adapter = Retrieval(request, ledger, client=client)
    frame = adapter.search("ARXIV", "opaque", 10)
    assert len(frame) == 1
    assert adapter.extract("ARXIV", "2001.00001").iloc[0].full_text == "fixture"
    with pytest.raises(GuardError):
        adapter.extract("ARXIV", "2501.00001")
    assert ledger.retrieval_calls == 2


def test_blocked_redirect_is_never_fetched():
    calls = []
    def backend(request):
        calls.append(str(request.url))
        if request.method == "POST":
            return httpx.Response(200, json={"results": [
                dict(url="https://allowed.example/page", title="Allowed", content="fixture"),
            ]})
        return httpx.Response(302, headers={"location": "https://blocked.example/source"})
    adapter = Retrieval(
        Request("x", "drb2", "opaque", blocked_urls=("https://blocked.example/source",), task_index=1),
        Ledger(limits()), enable_web=True, tavily_key="fixture",
        client=httpx.Client(transport=httpx.MockTransport(backend)),
    )
    adapter.search("TAVILY", "opaque", 2)
    with pytest.raises(GuardError):
        adapter.extract("TAVILY", "https://allowed.example/page")
    assert calls == ["https://api.tavily.com/search", "https://allowed.example/page"]


def test_blocked_title_after_redirect_is_not_returned():
    def backend(request):
        if request.method == "POST":
            return httpx.Response(200, json={"results": [
                dict(url="https://allowed.example/page", title="Allowed", content="fixture"),
            ]})
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<title>The prohibited source title</title><p>hidden fixture</p>")
    adapter = Retrieval(
        Request("x", "drb2", "opaque", blocked_titles=("The prohibited source title",), task_index=1),
        Ledger(limits()), enable_web=True, tavily_key="fixture",
        client=httpx.Client(transport=httpx.MockTransport(backend)),
    )
    adapter.search("TAVILY", "opaque", 2)
    with pytest.raises(GuardError):
        adapter.extract("TAVILY", "https://allowed.example/page")


def test_real_overlay_import_and_agent_merge(tmp_path):
    module, manifest = load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    from deepscholar_base.search.agentic_search import AgentContext
    ctx = AgentContext(None, None, None, [])
    ctx.merge_papers_df(pd.DataFrame([dict(url="u1", snippet="old", title="title", date="date")]))
    ctx.merge_papers_df(pd.DataFrame([dict(url="u2", snippet="new")]))
    ctx.merge_papers_df(pd.DataFrame([dict(url="u1", snippet="read", title="", date="")]))
    assert set(ctx.papers_df.url) == {"u1", "u2"}
    assert ctx.papers_df.iloc[0].snippet == "read"
    assert ctx.papers_df.iloc[0].title == "title"


def test_real_overlay_sdk_bridge_keeps_key_and_model_settings():
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    from deepscholar_base.search.agentic_search import _lotus_lm_to_openai_lm
    from deepscholar_base.configs import Configs
    from lotus.models import LM
    lm = LM(model="openai/fixture", api_base="http://127.0.0.1:9/v1", api_key="fixture", max_tokens=123)
    cfg = Configs(lm=lm)
    model, settings = _lotus_lm_to_openai_lm(cfg, cfg.search_lm)
    assert model.model == "fixture"
    assert settings.max_tokens == 123
    assert cfg.search_lm.max_tokens == 123
    assert lm.kwargs["max_completion_tokens"] == 123


def test_modified_overlay_rejected(tmp_path):
    path, manifest = materialize(ROOT / "third_party/deepscholar-bench", tmp_path)
    (path / "deepscholar_base/configs.py").write_text("# altered")
    with pytest.raises(ValueError):
        materialize(ROOT / "third_party/deepscholar-bench", tmp_path)
