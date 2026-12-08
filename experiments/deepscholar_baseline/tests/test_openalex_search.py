import json
import httpx
import pytest

from experiments.deepscholar_baseline.budget import GuardError, MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.retrieval import Retrieval
from scripts.prepare_qwen35_benchmarks import build_rqa_test_100


def _inv_index(text: str) -> dict[str, list[int]]:
    idx = {}
    for pos, word in enumerate(text.split()):
        idx.setdefault(word, []).append(pos)
    return idx


def _work(wid: str, title: str, abstract: str, *, doi=None, landing=None, date="2023-05-01", cites=10, refs=()):
    return {
        "id": f"https://openalex.org/{wid}",
        "title": title,
        "doi": doi,
        "publication_date": date,
        "abstract_inverted_index": _inv_index(abstract),
        "primary_location": {"landing_page_url": landing} if landing else {},
        "locations": [{"landing_page_url": landing}] if landing else [],
        "cited_by_count": cites,
        "referenced_works": list(refs),
        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
    }


def _rqa_adapter(transport):
    ledger = MatchedLedger(MatchedLimits(), acquisition_limit=5)
    req = Request("q000", "researchqa", "Clinical effect of vitamin D on asthma", original_id="orig-0")
    retrieval = Retrieval(
        req,
        ledger,
        client=httpx.Client(transport=httpx.MockTransport(transport)),
        search_backend="openalex",
    )
    return retrieval, ledger


def test_deepscholar_rejects_openalex_search_backend():
    ledger = MatchedLedger(MatchedLimits())
    req = Request("fixture", "deepscholar", "OPAQUE", "2024-01-01", 0, blocked_urls=("https://arxiv.org/abs/2001.00001",))
    with pytest.raises(GuardError, match="arXiv-only"):
        Retrieval(req, ledger, search_backend="openalex")


def test_openalex_search_reconstructs_abstracts_and_tracks_ids():
    seen_params = []

    def transport(request):
        assert request.url.host == "api.openalex.org"
        seen_params.append(dict(request.url.params))
        return httpx.Response(200, json={"results": [
            _work(
                "W101",
                "Randomized trial of vitamin D in asthma",
                "Vitamin D supplementation reduced asthma exacerbations.",
                doi="https://doi.org/10.1000/asthma.1",
            ),
            _work(
                "W102",
                "Observational lung cohort",
                "Lung function improved across adults.",
                landing="https://pubmed.ncbi.nlm.nih.gov/12345/",
            ),
            # Missing abstract -> filtered out before admission
            {
                "id": "https://openalex.org/W103",
                "title": "Empty abstract work",
                "doi": "https://doi.org/10.1000/empty",
                "abstract_inverted_index": None,
            },
        ]})

    retrieval, ledger = _rqa_adapter(transport)
    frame = retrieval.search("ARXIV", "vitamin D asthma trial", K=10)
    assert seen_params[0]["filter"] == "has_abstract:true"
    assert list(frame.columns) == ["title", "link", "abstract", "date"] or list(frame.columns) == ["title", "link", "abstract", "published"]
    assert frame["link"].tolist() == [
        "https://doi.org/10.1000/asthma.1",
        "https://pubmed.ncbi.nlm.nih.gov/12345/",
    ]
    assert frame["abstract"].tolist()[0] == "Vitamin D supplementation reduced asthma exacerbations."
    assert retrieval.openalex_ids["doi.org/10.1000/asthma.1"] == "https://openalex.org/W101"
    assert retrieval.openalex_ids["pubmed.ncbi.nlm.nih.gov/12345"] == "https://openalex.org/W102"
    assert ledger.acquisition_queries == 1
    assert retrieval.audit[-1]["provider"] == "openalex"
    # extract() resolves non-arXiv URLs cleanly when OpenAlex backend is enabled
    extracted = retrieval.extract("ARXIV", "https://doi.org/10.1000/asthma.1")
    assert "Vitamin D supplementation" in extracted["full_text"].iloc[0]


def test_openalex_citation_and_cocitation_hops_work_for_non_arxiv_seeds():
    def transport(request):
        assert request.url.host == "api.openalex.org"
        if request.url.path == "/works/W101":
            return httpx.Response(200, json=_work(
                "W101", "Seed A", "Seed A abstract",
                doi="https://doi.org/10.1000/seed.a",
                refs=["https://openalex.org/W201"],
            ))
        flt = request.url.params.get("filter", "")
        if flt.startswith("openalex_id:https://openalex.org/W101|https://openalex.org/W102"):
            return httpx.Response(200, json={"results": [
                {"id": "https://openalex.org/W101", "referenced_works": ["https://openalex.org/W301", "https://openalex.org/W302"]},
                {"id": "https://openalex.org/W102", "referenced_works": ["https://openalex.org/W301", "https://openalex.org/W302"]},
            ]})
        if flt.startswith("openalex_id:https://openalex.org/W301"):
            return httpx.Response(200, json={"results": [
                _work("W302", "Generic Stat Primer", "General statistical primer.", doi="https://doi.org/10.1000/gen", cites=200000),
                _work("W301", "Specific Asthma Mechanism", "Specific bronchial mechanism study.", doi="https://doi.org/10.1000/spec", cites=120),
            ]})
        if "openalex_id:https://openalex.org/W201" in flt:
            return httpx.Response(200, json={"results": [
                _work("W201", "Ref Paper", "Foundational trial design.", doi="https://doi.org/10.1000/ref.201"),
            ]})
        if flt.startswith("cites:https://openalex.org/W101"):
            return httpx.Response(200, json={"results": [
                _work("W202", "Citing Paper", "Follow-up meta analysis.", doi="https://doi.org/10.1000/cite.202"),
            ]})
        raise AssertionError(f"Unexpected OpenAlex request: {request.url}")

    retrieval, ledger = _rqa_adapter(transport)
    for wid, url, title in [
        ("W101", "https://doi.org/10.1000/seed.a", "Seed A"),
        ("W102", "https://doi.org/10.1000/seed.b", "Seed B"),
    ]:
        retrieval._admit({"url": url, "title": title, "snippet": f"{title} abstract", "date": "2022-01-01"})
        retrieval.openalex_ids[url.replace("https://", "")] = f"https://openalex.org/{wid}"

    hop_df = retrieval.citation_hop("https://doi.org/10.1000/seed.a", K=10, select=lambda rows: range(len(rows)))
    assert hop_df["link"].tolist() == [
        "https://doi.org/10.1000/ref.201",
        "https://doi.org/10.1000/cite.202",
    ]

    cocite_df = retrieval.cocitation_hop(
        ["https://doi.org/10.1000/seed.a", "https://doi.org/10.1000/seed.b"],
        K=10,
        select=lambda rows: range(len(rows)),
    )
    # Specificity penalty puts W301 ahead of ultra-high-citation W302
    assert cocite_df["link"].tolist() == [
        "https://doi.org/10.1000/spec",
        "https://doi.org/10.1000/gen",
    ]
    assert ledger.acquisition_queries == 2


def test_build_rqa_test_100_stratified(tmp_path):
    domains = (
        [("Health", 200), ("Physical", 150), ("CS", 150), ("Humanities", 100), ("Social", 100), ("Econ", 76)]
    )
    rows, ids = [], []
    idx = 0
    for dom, count in domains:
        for _ in range(count):
            qid = f"id-{idx:04d}"
            rows.append({"id": qid, "general_domain": dom, "query": f"Question {idx} about {dom}?"})
            ids.append(qid)
            idx += 1
    test_path = tmp_path / "test.json"
    ids_path = tmp_path / "subset.json"
    test_path.write_text(json.dumps(rows))
    ids_path.write_text(json.dumps(ids))

    manifest = build_rqa_test_100(test_path, ids_path)
    assert len(manifest) == 100
    assert [m["case_id"] for m in manifest] == [f"q{i:03d}" for i in range(100)]
    # Reusing the same seed must preserve both question selection and order.
    manifest2 = build_rqa_test_100(test_path, ids_path)
    assert manifest == manifest2


def test_narrative_for_length_check_normalizes_expanded_citation_links():
    from experiments.deepscholar_baseline.runtime import _narrative_for_length_check

    expanded = (
        r"Keratoplasty improves vision \[[Author' 2024-01-01](https://doi.org/10.1097/ICO.0000000000002845)\] "
        r"and lowers rejection \[[Smith 2023-05-12](https://openalex.org/W1234567890)\]."
    )
    assert _narrative_for_length_check(expanded) == "Keratoplasty improves vision [0] and lowers rejection [0]."
    prose = "Normal prose with [brackets] and a plain word remains unchanged."
    assert _narrative_for_length_check(prose) == prose
