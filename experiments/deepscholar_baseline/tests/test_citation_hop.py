import httpx
import pytest

from experiments.deepscholar_baseline.budget import (
    BudgetExhausted, GuardError, MatchedLedger, MatchedLimits, ProviderUnavailable,
)
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.retrieval import Retrieval
from .test_guards import atom


def adapter(transport, **kwargs):
    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(
        Request("fixture", "deepscholar", "OPAQUE", "2024-01-01", 0,
                blocked_urls=("https://arxiv.org/abs/2001.00004",)),
        ledger, client=httpx.Client(transport=httpx.MockTransport(transport)), **kwargs,
    )
    retrieval._admit(dict(url="https://arxiv.org/abs/2001.00001",
                         title="Seed", snippet="Seed abstract", date="2020-01-01"))
    return retrieval, ledger


def test_graph_edges_hydration_cutoff_dedup_and_accounting():
    calls, waits = [], []
    def transport(request):
        calls.append(request)
        if request.url.host == "api.openalex.org":
            if "/https://doi.org/" in request.url.path:
                return httpx.Response(200, json={
                    "id": "https://openalex.org/W1", "referenced_works": ["https://openalex.org/W2"],
                })
            return httpx.Response(200, json={"results": [
                {"locations": [{"landing_page_url": f"https://arxiv.org/abs/{aid}"}], "title": "Neighbor"}
                for aid in ["2001.00002v2", "2001.00002", "2001.00003",
                            "2001.00004", "not-an-id", "2001.00001"]
            ]})
        assert "search_query" not in request.url.params
        assert request.url.params["id_list"] == "2001.00002,2001.00003"
        return httpx.Response(200, content=atom([
            dict(id=f"http://arxiv.org/abs/{aid}", title="Neighbor", summary="Evidence", published=date)
            for aid, date in [("2001.00002", "2020-01-01"), ("2001.00003", "2024-01-01"),
                              ("2001.00005", "2020-01-01")]
        ]))
    retrieval, ledger = adapter(transport, sleep=waits.append, clock=lambda: 0)
    frame = retrieval.citation_hop("https://arxiv.org/abs/2001.00001")
    assert frame["link"].tolist() == ["http://arxiv.org/abs/2001.00002"]
    assert ledger.acquisition_queries == 1 and ledger.retrieval_calls == 4
    assert waits == [3.0, 3.0]
    assert len(calls) == 4
    assert {e["direction"] for e in retrieval.audit[-1]["edges"]} == {"references", "citations"}


def test_missing_seed_returns_empty_without_keyword_fallback():
    retrieval, ledger = adapter(lambda r: httpx.Response(404))
    assert retrieval.citation_hop("https://arxiv.org/abs/2001.00001").empty
    assert ledger.acquisition_queries == ledger.retrieval_calls == 1
    assert ledger.fatal is None and retrieval.audit[-1]["seed_missing"]


def test_graph_failure_is_terminal_and_never_falls_back():
    retrieval, ledger = adapter(lambda r: httpx.Response(429), sleep=lambda _: None)
    with pytest.raises(ProviderUnavailable):
        retrieval.citation_hop("https://arxiv.org/abs/2001.00001")
    assert ledger.retrieval_calls == 3 and ledger.fatal


def test_hop_validates_admission_bounds_and_shared_quota():
    retrieval, ledger = adapter(lambda r: httpx.Response(200, json={
        "id": "https://openalex.org/W1", "referenced_works": [],
    }))
    with pytest.raises(GuardError):
        retrieval.citation_hop("https://arxiv.org/abs/2001.00002")
    with pytest.raises(GuardError):
        retrieval.citation_hop("https://arxiv.org/abs/2001.00001", K=31)
    for _ in range(4):
        retrieval.citation_hop("https://arxiv.org/abs/2001.00001", direction="references")
    with pytest.raises(BudgetExhausted):
        retrieval.citation_hop("https://arxiv.org/abs/2001.00001")
    assert ledger.acquisition_queries == 4 and ledger.retrieval_calls == 1


def test_openalex_rate_limit_recovery_and_cache():
    calls, waits = [], []
    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"id": "https://openalex.org/W1", "referenced_works": []})
    retrieval, ledger = adapter(transport, sleep=waits.append, clock=lambda: 0)
    for _ in range(2):
        assert retrieval.citation_hop("https://arxiv.org/abs/2001.00001", direction="references").empty
    assert ledger.retrieval_calls == len(calls) == 2
    assert ledger.acquisition_queries == 2 and ledger.fatal is None
    assert waits == [7.0, 3.0]


def test_arxiv_ids_from_openalex_locations_or_doi_only():
    assert Retrieval._openalex_arxiv_id({"doi": "https://doi.org/10.48550/arXiv.2001.00002v2"}) == "2001.00002"
    assert Retrieval._openalex_arxiv_id({"locations": [
        {"pdf_url": "https://arxiv.org/pdf/hep-th/9901001"}],
    }) == "hep-th/9901001"
    assert Retrieval._openalex_arxiv_id({"locations": [
        {"landing_page_url": "https://evil.example/arxiv.org/abs/2001.00002"}],
    }) is None
