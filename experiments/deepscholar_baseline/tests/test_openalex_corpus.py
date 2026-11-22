"""OpenAlex corpus: every arm's search and every citation hop draw on OpenAlex works."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml

from experiments.deepscholar_baseline.budget import (
    GuardError, MatchedLedger, MatchedLimits, ProviderUnavailable,
)
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.launch import freeze, sha
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.runtime import run_guarded
from .test_citation_hop import HopBackend
from .test_end_to_end import tokenizer

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/deepscholar_baseline"
ARMS = ["deepscholar", "simple", "mot", "mot_no_specialization", "mot_hop_d1", "mot_hop_d2", "mot_hop_d3"]
KEY = "oa-secret-key"


def work(wid, title, abstract, doi=None, arxiv=None, refs=(), date="2020-05-01"):
    index = {}
    for position, word in enumerate((abstract or "").split()):
        index.setdefault(word, []).append(position)
    locations = [{"landing_page_url": f"https://arxiv.org/abs/{arxiv}"}] if arxiv else [
        {"landing_page_url": f"https://publisher.example/{wid}"}]
    return {"id": f"https://openalex.org/{wid}", "doi": f"https://doi.org/{doi}" if doi else None,
            "display_name": title, "publication_date": date, "publication_year": int(date[:4]),
            "abstract_inverted_index": index or None, "locations": locations,
            "referenced_works": [f"https://openalex.org/{r}" for r in refs]}


class OpenAlex:
    """Search, id-filter and single-work endpoints; any other host fails the test."""

    def __init__(self, search, works=(), responses=None):
        self.search, self.works = list(search), {w["id"].rsplit("/", 1)[-1]: w for w in works}
        self.responses = responses or []  # forced responses, served first
        self.requests = []

    def __call__(self, request):
        assert request.url.host == "api.openalex.org", f"unexpected host {request.url.host}"
        self.requests.append(request)
        if self.responses:
            return self.responses.pop(0)
        params = request.url.params
        if request.url.path.startswith("/works/"):
            wid = request.url.path.rsplit("/", 1)[-1]
            w = self.works.get(wid)
            return httpx.Response(200, json=w) if w else httpx.Response(404, json={"error": "not found"})
        if params.get("filter", "").startswith("openalex:"):
            ids = params["filter"].removeprefix("openalex:").split("|")
            return httpx.Response(200, json={"results": [self.works[i] for i in reversed(ids) if i in self.works]})
        if " OR " in params.get("search", "") or self.search:
            results = self.search if " OR " not in params.get("search", "") or not self.search else self.search
            return httpx.Response(200, json={"results": results})
        return httpx.Response(200, json={"results": []})


def adapter(provider, request=None, **kwargs):
    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(request or Request("fixture", "researchqa", "OPAQUE"), ledger, corpus="openalex",
                          openalex_key=KEY, client=httpx.Client(transport=httpx.MockTransport(provider)),
                          **kwargs)
    return retrieval, ledger


def test_search_admits_works_with_abstracts_and_prefers_arxiv_urls():
    provider = OpenAlex([
        work("W1", "An arXiv paper", "first second third", arxiv="2001.00001"),
        work("W2", "An arXiv DOI paper", "alpha beta", doi="10.48550/arXiv.2002.00002"),
        work("W3", "A journal paper", "journal abstract text", doi="10.1016/j.x.2020.1"),
        work("W4", "No abstract", None, doi="10.1016/j.x.2020.2"),
    ])
    retrieval, ledger = adapter(provider)
    frame = retrieval.search("ARXIV", 'battery "thermal" management', 50)
    assert frame["link"].tolist() == ["http://arxiv.org/abs/2001.00001", "http://arxiv.org/abs/2002.00002",
                                      "https://doi.org/10.1016/j.x.2020.1"]
    assert frame["abstract"].tolist()[2] == "journal abstract text"  # rebuilt in word order
    params = provider.requests[0].url.params
    assert params["search"] == "battery thermal management" and params["api_key"] == KEY
    assert params["filter"] == "has_abstract:true"
    assert retrieval.oa_ids["doi.org/10.1016/j.x.2020.1"] == "W3"
    assert retrieval.audit[-1] == {"operation": "search", "corpus": "OPENALEX", "returned": 3, "accepted": 3}
    assert ledger.acquisition_queries == 1
    assert KEY not in json.dumps(retrieval.audit)


def test_empty_search_is_retried_once_as_an_or_of_terms():
    provider = OpenAlex([], responses=[httpx.Response(200, json={"results": []}),
                                       httpx.Response(200, json={"results": [work("W1", "T", "a b", doi="10.1/x")]})])
    retrieval, ledger = adapter(provider)
    assert len(retrieval.search("ARXIV", "Battery cooling", 50)) == 1
    assert provider.requests[1].url.params["search"] == "battery OR cooling"
    assert ledger.acquisition_queries == 1 and ledger.retrieval_calls == 2


def test_hop_uses_stored_references_in_one_batched_request():
    cited = [work("W7", "Cited journal paper", "cited one", doi="10.1016/j.y.2018.3", date="2018-01-01"),
             work("W8", "Cited arXiv paper", "cited two", arxiv="1801.00005", date="2018-01-02"),
             work("W9", "Cited without abstract", None, doi="10.1016/j.z.2017.4")]
    provider = OpenAlex([work("W3", "Seed", "seed abstract", doi="10.1016/j.x.2020.1", refs=["W7", "W8", "W9", "W99"])],
                        cited)
    retrieval, ledger = adapter(provider)
    retrieval.search("ARXIV", "seed", 50)
    frame = retrieval.citation_hop("https://doi.org/10.1016/j.x.2020.1", max_depth=1)
    assert frame["link"].tolist() == ["https://doi.org/10.1016/j.y.2018.3", "http://arxiv.org/abs/1801.00005"]
    assert provider.requests[-1].url.params["filter"] == "openalex:W7|W8|W9|W99"
    assert retrieval.hop_depth["doi.org/10.1016/j.y.2018.3"] == 1
    record = retrieval.audit[-1]
    assert (record["corpus"], record["references_returned"], record["with_abstract"], record["returned"]) == (
        "openalex", 4, 2, 2)
    assert ledger.acquisition_queries == 2 and ledger.retrieval_calls == 2


def test_daily_budget_429_is_terminal_and_transient_429_is_retried():
    waits = []
    retrieval, ledger = adapter(OpenAlex([], responses=[
        httpx.Response(429, text="Rate limit: daily budget exhausted")]), sleep=waits.append)
    with pytest.raises(ProviderUnavailable):
        retrieval.search("ARXIV", "q", 50)
    assert waits == [] and ledger.fatal.startswith("Provider unavailable: openalex (429)")
    waits = []
    retrieval, ledger = adapter(OpenAlex([work("W1", "T", "a b", doi="10.1/x")], responses=[
        httpx.Response(429, text="Too many requests")]), sleep=waits.append)
    assert len(retrieval.search("ARXIV", "q", 50)) == 1 and waits == [5.0]


def test_openalex_corpus_is_refused_for_deepscholar():
    with pytest.raises(GuardError, match="arXiv-only"):
        adapter(OpenAlex([]), Request("x", "deepscholar", "q", "2025-01-01", 0,
                                      blocked_urls=("https://arxiv.org/abs/2001.00009",)))


def chain():
    works = [work(f"W{n}", f"Paper {n}", f"Abstract {n} words", doi=f"10.1016/j.x.{n}",
                  refs=[f"W{n + 1}"]) for n in range(1, 7)]
    return OpenAlex([works[0]], works)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_on_openalex_and_the_key_never_reaches_an_artifact(tmp_path, arm):
    settings = Settings(**yaml.safe_load((CONFIGS / f"matched_openalex_{arm}.yaml").read_text()))
    assert settings.corpus == "openalex"
    output = tmp_path / arm
    provider = chain()
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE_OFFLINE", original_id="fixture-only"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(HopBackend())),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(provider)), openalex_key=KEY,
    ))
    assert outcome["status"] == "completed", (output / "stats.json").read_text()
    assert outcome["corpus"] == "openalex" and outcome["openalex_keyed"] is True
    sources = json.loads((output / "sources.json").read_text())
    assert sources and all(s["url"].startswith("https://doi.org/10.1016/") for s in sources)
    assert all(r.url.params.get("api_key") == KEY for r in provider.requests)
    for artifact in output.iterdir():
        assert KEY not in artifact.read_text()
    if arm.startswith("mot_hop"):
        depth = int(arm[-1])
        summary = [a["hop_summary"] for a in json.loads((output / "profile-metrics.json").read_text())
                   ["comparison_audit"] if "hop_summary" in a][0]
        assert summary["max_depth_reached"] == depth


def test_frozen_openalex_release_records_the_corpus(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(example_id="fixture", benchmark="researchqa",
                                      prompt="OPAQUE_OFFLINE", original_id="fixture")))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(dict(
        scope="approved_nonbiological_development", request_sha256=sha(request),
        existing_dataset_provenance="OFFLINE_FIXTURE_ONLY", approval_reference="OFFLINE_FIXTURE_ONLY")))
    contract = freeze(request, scope, CONFIGS / "matched_openalex_mot_hop_d3.yaml",
                      CONFIGS / "matched_300k.yaml", tmp_path / "bundle")["comparison_contract"]
    assert contract["corpus"] == "openalex"
    assert contract["evidence_access"].startswith("OpenAlex papers with abstracts")


def test_hop_falls_back_to_the_other_id_filter_spelling():
    cited = [work("W7", "Cited", "cited words", doi="10.1016/j.y.2018.3")]
    class Picky(OpenAlex):
        def __call__(self, request):
            f = request.url.params.get("filter", "")
            if f.startswith("openalex:"):
                self.requests.append(request)
                return httpx.Response(400, json={"error": "Invalid query parameters"})
            if f.startswith("ids.openalex:"):
                self.requests.append(request)
                ids = f.removeprefix("ids.openalex:").split("|")
                return httpx.Response(200, json={"results": [self.works[i] for i in ids if i in self.works]})
            return super().__call__(request)
    provider = Picky([work("W3", "Seed", "seed words", doi="10.1016/j.x.2020.1", refs=["W7"])], cited)
    retrieval, ledger = adapter(provider)
    retrieval.search("ARXIV", "seed", 50)
    frame = retrieval.citation_hop("https://doi.org/10.1016/j.x.2020.1", max_depth=1)
    assert frame["link"].tolist() == ["https://doi.org/10.1016/j.y.2018.3"]
    assert retrieval.audit[-1]["id_filter"] == "ids.openalex" and ledger.fatal is None


def test_600k_ceiling_is_accepted_only_for_the_openalex_corpus(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(example_id="fixture", benchmark="researchqa",
                                      prompt="OPAQUE_OFFLINE", original_id="fixture")))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps(dict(
        scope="approved_nonbiological_development", request_sha256=sha(request),
        existing_dataset_provenance="OFFLINE_FIXTURE_ONLY", approval_reference="OFFLINE_FIXTURE_ONLY")))
    contract = freeze(request, scope, CONFIGS / "matched_openalex_mot.yaml",
                      CONFIGS / "matched_600k.yaml", tmp_path / "openalex")["comparison_contract"]
    assert contract["shared_total_model_tokens"] == 600000
    assert contract["soft_planning_targets"] == {"search": 240000, "filter_rank": 335000,
                                                 "synthesis_and_contingency": 25000}
    for config in ("matched_mot.yaml", "matched_wide_mot.yaml"):
        with pytest.raises(GuardError, match="only for the OpenAlex corpus"):
            freeze(request, scope, CONFIGS / config, CONFIGS / "matched_600k.yaml", tmp_path / config)
        assert not (tmp_path / config).exists()

