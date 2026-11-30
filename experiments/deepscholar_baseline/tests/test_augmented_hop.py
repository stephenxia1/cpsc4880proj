import json
from types import SimpleNamespace

import httpx

from experiments.deepscholar_baseline.augmented_hop import augmented_hop
from .test_citation_hop import adapter
from .test_guards import atom


def test_augmented_hop_admits_only_selected_new_eligible_neighbors():
    ids = ["2001.00002", "2001.00003", "2001.00004", "2001.00005", "2001.00006"]
    seed = "https://arxiv.org/abs/2001.00001"

    def transport(request):
        if request.url.host == "api.openalex.org":
            if "/https://doi.org/" in request.url.path:
                return httpx.Response(200, json={
                    "id": "https://openalex.org/W1", "referenced_works": ["https://openalex.org/W2"],
                })
            return httpx.Response(200, json={"results": [
                {"doi": f"https://doi.org/10.48550/arXiv.{aid}"} for aid in ids
            ]})
        return httpx.Response(200, content=atom([
            dict(id=f"http://arxiv.org/abs/{aid}v2", title=aid, summary="Evidence",
                 published="2024-02-01" if aid == "2001.00005" else "2020-01-01")
            for aid in ids if aid != "2001.00004"
        ]))

    retrieval, ledger = adapter(transport, sleep=lambda _: None, clock=lambda: 0)
    retrieval._admit(dict(url="https://arxiv.org/abs/2001.00006v1",
                          title="Existing", snippet="Original", date="2020-01-01"))

    def model(_, payload, response_format):
        payload = json.loads(payload)
        if "neighbors" not in payload:
            return response_format(gap="Missing method", seed_id="S1")
        assert payload["gap"] == "Missing method"
        assert [x["title"] for x in payload["neighbors"]] == ids[:2]
        assert len(retrieval.sources) == 2  # Nothing admitted before selection.
        return response_format(selected_ids=["N2", "N2"])

    cfg = SimpleNamespace(search_lm=SimpleNamespace(get_completion=model))
    audit = []
    result = augmented_hop(cfg, "Target", "Prior evidence", {"S1": {"url": seed}}, retrieval, audit)
    assert result["title"].tolist() == ["2001.00003"]
    assert len(retrieval.sources) == 3
    assert ledger.acquisition_queries == 1
    assert audit[0]["new_sources"] == 1
    assert audit[0]["added_urls"] == result["url"].tolist()


def test_no_gap_does_not_call_provider():
    def fail(_):
        raise AssertionError("No network call expected")

    retrieval, ledger = adapter(fail)
    cfg = SimpleNamespace(search_lm=SimpleNamespace(get_completion=lambda *a, response_format:
                                                   response_format(gap="", seed_id="S1")))
    audit = []
    assert augmented_hop(cfg, "Target", "", {"S1": {"url": "unused"}}, retrieval, audit) is None
    assert audit[0]["skipped"] == "no_actionable_gap"
    assert ledger.acquisition_queries == 0
