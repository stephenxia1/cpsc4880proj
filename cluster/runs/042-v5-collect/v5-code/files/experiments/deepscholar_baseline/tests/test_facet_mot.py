from contextlib import contextmanager
import json
from types import SimpleNamespace

import pandas as pd

from experiments.deepscholar_baseline.facet_mot import (
    Facet,
    FacetPlan,
    HOP_SEEDS,
    NEIGHBOR_LIMIT,
    build_facet_outline,
    filter_expand_select,
)
from experiments.deepscholar_baseline.integration import Settings
from scripts.baseline_release import released_arm


class Config(SimpleNamespace):
    def model_copy(self, *, update):
        return Config(**(vars(self) | update))


def frame(*names):
    return pd.DataFrame([
        {
            "url": f"https://arxiv.org/abs/{name}",
            "title": name,
            "snippet": f"target method details for {name}",
            "date": "2020-01-01",
            "context": name,
        }
        for name in names
    ])


def test_passthrough_under_cap_skips_llm_selection_and_hops_two_seeds():
    filter_lm_calls = []
    cfg = Config(
        use_sem_filter=True,
        use_sem_topk=True,
        final_max_results_count=10,
        sem_topk_kwargs={},
        filter_lm=SimpleNamespace(get_completion=lambda *a, **kw: filter_lm_calls.append(a)),
    )
    s1, s2, rejected = "2001.00001", "2001.00002", "2001.00003"
    n1, n2, irrelevant = "2001.00004", "2001.00005", "2001.00006"
    calls, stages, hop_seeds, audit = [], [], [], []

    def native_filter(config, docs, topic):
        calls.append((config.use_sem_filter, config.use_sem_topk, docs["title"].tolist()))
        assert not config.use_sem_topk
        return docs[~docs["title"].isin([rejected, irrelevant])]

    def hop(url, *, K, select):
        assert K == NEIGHBOR_LIMIT
        assert list(select([{}, {}])) == [0, 1]
        hop_seeds.append(url)
        if url.endswith(s1):
            return frame(n1, irrelevant).rename(
                columns={"url": "link", "snippet": "abstract", "date": "published"}
            )
        return frame(n1, n2).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"}
        )

    @contextmanager
    def measure(name):
        stages.append(name)
        yield

    selected = filter_expand_select(
        native_filter,
        cfg,
        frame(s1, s2, rejected),
        "target method",
        SimpleNamespace(citation_hop=hop, facets=[]),
        audit,
        measure,
    )
    assert len(hop_seeds) == HOP_SEEDS
    assert [u.rsplit("/", 1)[-1] for u in hop_seeds] == [s1, s2]
    assert calls == [
        (True, False, [s1, s2, rejected]),
        (True, False, [n1, irrelevant, n2]),
    ]
    assert stages == ["initial_relevance", "hop_discovery", "hop_relevance"]
    assert filter_lm_calls == []
    assert selected["title"].tolist() == [s1, s2, n1, n2]
    assert audit[0]["selection_mode"] == "passthrough_under_cap"
    assert audit[0]["selected_neighbor_urls"] == [
        f"https://arxiv.org/abs/{n1}",
        f"https://arxiv.org/abs/{n2}",
    ]


def test_over_cap_runs_single_call_listwise_coverage_selection_with_backfill():
    prompts = []

    def fake_completion(instruction, user_payload, response_format=None):
        prompts.append((instruction, json.loads(user_payload)))
        # Return only 2 IDs when cap=3 to verify deterministic backfill.
        return response_format(selected_ids=["C4", "C2"])

    cfg = Config(
        use_sem_filter=True,
        use_sem_topk=True,
        final_max_results_count=3,
        sem_topk_kwargs={},
        filter_lm=SimpleNamespace(get_completion=fake_completion),
    )
    s1, s2, s3, n1, n2 = ("2001.00001", "2001.00002", "2001.00003", "2001.00004", "2001.00005")
    stages, audit = [], []

    def native_filter(config, docs, topic):
        assert not config.use_sem_topk
        return docs

    def hop(url, *, K, select):
        if url.endswith(s1):
            return frame(n1).rename(
                columns={"url": "link", "snippet": "abstract", "date": "published"}
            )
        return frame(n2).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"}
        )

    @contextmanager
    def measure(name):
        stages.append(name)
        yield

    retrieval = SimpleNamespace(
        citation_hop=hop,
        facets=[{"name": "core method", "covered": True}, {"name": "scaling", "covered": False}],
    )
    selected = filter_expand_select(
        native_filter, cfg, frame(s1, s2, s3), "target method", retrieval, audit, measure
    )
    assert len(prompts) == 1
    assert prompts[0][1]["facets"] == retrieval.facets
    assert [c["origin"] for c in prompts[0][1]["candidates"]] == [
        "search", "search", "search", "hop", "hop",
    ]
    assert stages == ["initial_relevance", "hop_discovery", "hop_relevance", "coverage_select"]
    # C4=n1, C2=s2, then backfilled with C1=s1
    assert selected["title"].tolist() == [n1, s2, s1]
    assert audit[0]["selection_mode"] == "listwise_coverage"
    assert audit[0]["selected_count"] == 3
    assert audit[0]["selected_neighbor_urls"] == [f"https://arxiv.org/abs/{n1}"]


def test_no_passing_seed_does_not_hop():
    cfg = Config(use_sem_filter=True, use_sem_topk=True, final_max_results_count=30, sem_topk_kwargs={})
    audit = []
    result = filter_expand_select(
        lambda _c, d, _t: d.iloc[:0], cfg, frame("2001.00001"), "target", object(), audit
    )
    assert result.empty
    assert audit[0]["skipped"] == "no_relevant_seed"


def test_settings_and_release_accept_facet_mot():
    s = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot",
    )
    assert s.architecture == "facet_mot"
    assert released_arm({"architecture": "facet_mot"}) == "facet_mot"
    plan = FacetPlan(
        facets=[Facet(name="a", covered=True), Facet(name="b", covered=False)],
        query_1="event camera downsampling",
        query_2="asynchronous stream decimation",
    )
    assert len(plan.facets) == 2

    s_out = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_outline",
    )
    assert s_out.architecture == "facet_mot_outline"
    assert released_arm({"architecture": "facet_mot_outline"}) == "facet_mot_outline"


def test_build_facet_outline_formats_themes_and_unassigned():
    prompts, stages, audit = [], [], []

    def fake_completion(instruction, user_payload, response_format=None):
        prompts.append((instruction, json.loads(user_payload)))
        return response_format(
            themes=[
                {
                    "title": "Compression Methods",
                    "summary": "Early entropy coding approaches reduce event rate.",
                    "paper_ids": ["1", "3"],
                },
                {
                    "title": "Downsampling Filters",
                    "summary": "Spatial decimation methods preserve salient motion.",
                    "paper_ids": ["2"],
                },
            ]
        )

    cfg = Config(filter_lm=SimpleNamespace(get_completion=fake_completion))

    @contextmanager
    def measure(name):
        stages.append(name)
        yield

    retrieval = SimpleNamespace(facets=[{"name": "downsampling", "covered": False}])
    docs = frame("2001.00001", "2001.00002", "2001.00003", "2001.00004")
    outline = build_facet_outline(cfg, docs, "target method", retrieval, audit, measure)

    assert len(prompts) == 1
    assert [p["id"] for p in prompts[0][1]["papers"]] == ["1", "2", "3", "4"]
    assert prompts[0][1]["facets"] == retrieval.facets
    assert stages == ["facet_outline"]
    assert "### Compression Methods" in outline
    assert "([1], [3])" in outline
    assert "### Downsampling Filters" in outline
    assert "([2])" in outline
    assert "Additional relevant papers: [4]" in outline
    assert audit == [
        {
            "executed_tool": "facet_outline",
            "include_unassigned": True,
            "n_themes": 2,
            "assigned_count": 3,
            "total_docs": 4,
            "outline_chars": len(outline),
            "themes": [
                {"title": "Compression Methods", "paper_ids": ["1", "3"]},
                {"title": "Downsampling Filters", "paper_ids": ["2"]},
            ],
        }
    ]


def test_facet_mot_v2_uses_three_impact_sorted_seeds_and_omits_unassigned():
    import httpx
    from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
    from experiments.deepscholar_baseline.integration import Request
    from experiments.deepscholar_baseline.retrieval import Retrieval
    from .test_guards import atom

    # 1. Verify Retrieval.citation_hop(sort_by_citations=True) sorts and widens reference window.
    openalex_queries = []

    def transport(request):
        if request.url.host == "api.openalex.org":
            if "/https://doi.org/" in request.url.path:
                refs = [f"https://openalex.org/W{100 + i}" for i in range(25)]
                return httpx.Response(200, json={"id": "https://openalex.org/W1", "referenced_works": refs})
            openalex_queries.append(dict(request.url.params))
            return httpx.Response(200, json={"results": [
                {"locations": [{"landing_page_url": "https://arxiv.org/abs/2001.00002"}], "title": "Highly Cited"},
            ]})
        return httpx.Response(200, content=atom([
            dict(id="http://arxiv.org/abs/2001.00002", title="Highly Cited", summary="Evidence", published="2020-01-01"),
        ]))

    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(
        Request("fixture", "deepscholar", "OPAQUE", "2024-01-01", 0, blocked_urls=("https://arxiv.org/abs/2001.00099",)),
        ledger, client=httpx.Client(transport=httpx.MockTransport(transport)),
        sleep=lambda _: None, clock=lambda: 0,
    )
    retrieval._admit(dict(url="https://arxiv.org/abs/2001.00001", title="Seed", snippet="Seed abstract", date="2020-01-01"))
    hop_df = retrieval.citation_hop("https://arxiv.org/abs/2001.00001", K=12, sort_by_citations=True)
    assert hop_df["link"].tolist() == ["http://arxiv.org/abs/2001.00002"]
    assert len(openalex_queries) == 2
    assert all(q.get("sort") == "cited_by_count:desc" for q in openalex_queries)
    ref_filter = openalex_queries[0]["filter"]
    assert ref_filter.startswith("openalex_id:")
    assert len(ref_filter.split("|")) == 25  # all 25 references passed (not truncated to limit=6)

    # 2. Verify filter_expand_select with hop_seeds=3 and sort_by_citations=True.
    hop_calls, audit = [], []
    cfg = Config(
        use_sem_filter=True,
        use_sem_topk=True,
        final_max_results_count=10,
        sem_topk_kwargs={},
        filter_lm=SimpleNamespace(
            get_completion=lambda inst, pay, response_format=None: response_format(
                themes=[{"title": "Core", "summary": "Summary.", "paper_ids": ["1", "2"]}]
            )
        ),
    )

    def hop(url, *, K, select, sort_by_citations=False):
        hop_calls.append((url, K, sort_by_citations))
        return frame("2001.00009").rename(columns={"url": "link", "snippet": "abstract", "date": "published"})

    selected = filter_expand_select(
        lambda _c, d, _t: d, cfg,
        frame("2001.00001", "2001.00002", "2001.00003", "2001.00004"),
        "target method", SimpleNamespace(citation_hop=hop, facets=[]), audit,
        hop_seeds=3, sort_by_citations=True,
    )
    assert len(hop_calls) == 3
    assert all(k == NEIGHBOR_LIMIT and s is True for _, k, s in hop_calls)
    assert audit[0]["hop_seed_limit"] == 3
    assert audit[0]["sort_by_citations"] is True

    # 3. Verify build_facet_outline(..., include_unassigned=False) omits unassigned catch-all.
    outline_audit = []
    outline = build_facet_outline(
        cfg, selected.head(3), "target method", SimpleNamespace(facets=[]), outline_audit,
        include_unassigned=False,
    )
    assert "Additional relevant papers" not in outline
    assert outline_audit[0]["include_unassigned"] is False

    # 4. Verify Settings and released_arm accept facet_mot_v2.
    s_v2 = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_v2",
    )
    assert s_v2.architecture == "facet_mot_v2"
    assert released_arm({"architecture": "facet_mot_v2"}) == "facet_mot_v2"


def test_facet_mot_v3_cocitation_specificity_and_dense_outline():
    import httpx
    from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
    from experiments.deepscholar_baseline.facet_mot import V3_COCITE_K, V3_COCITE_SEEDS, V3_OUTLINE_MAX_PAPERS
    from experiments.deepscholar_baseline.integration import Request
    from experiments.deepscholar_baseline.retrieval import Retrieval
    from .test_guards import atom

    # 1. Verify Retrieval.cocitation_hop ranks specific sub-field papers above mega-cited generic ones,
    # makes 2 OpenAlex calls + 1 arXiv call, enforces cutoff/blocking, and charges 1 acquisition action.
    openalex_calls, arxiv_calls = [], []

    def transport(request):
        if request.url.host == "api.openalex.org":
            openalex_calls.append(dict(request.url.params))
            if len(openalex_calls) == 1:
                return httpx.Response(200, json={"results": [
                    {"id": "https://openalex.org/W1", "referenced_works": [
                        "https://openalex.org/W10", "https://openalex.org/W20", "https://openalex.org/W30",
                    ]},
                    {"id": "https://openalex.org/W2", "referenced_works": [
                        "https://openalex.org/W10", "https://openalex.org/W20",
                    ]},
                    {"id": "https://openalex.org/W3", "referenced_works": [
                        "https://openalex.org/W10", "https://openalex.org/W20",
                    ]},
                ]})
            return httpx.Response(200, json={"results": [
                # W10: 3 local co-cites, 200k global cites (generic classic)
                {"id": "https://openalex.org/W10", "title": "Generic Classic", "cited_by_count": 200000,
                 "locations": [{"landing_page_url": "https://arxiv.org/abs/2001.00010"}]},
                # W20: 3 local co-cites, 100 global cites (sub-field seminal -> higher specificity)
                {"id": "https://openalex.org/W20", "title": "Subfield Seminal", "cited_by_count": 100,
                 "locations": [{"landing_page_url": "https://arxiv.org/abs/2001.00020"}]},
                # W30: blocked/cutoff check -> post-cutoff paper excluded
                {"id": "https://openalex.org/W30", "title": "Future Paper", "cited_by_count": 500,
                 "locations": [{"landing_page_url": "https://arxiv.org/abs/2001.00030"}]},
            ]})
        arxiv_calls.append(dict(request.url.params))
        return httpx.Response(200, content=atom([
            dict(id="http://arxiv.org/abs/2001.00010", title="Generic Classic", summary="Generic.", published="2020-01-01"),
            dict(id="http://arxiv.org/abs/2001.00020", title="Subfield Seminal", summary="Specific.", published="2020-01-01"),
            dict(id="http://arxiv.org/abs/2001.00030", title="Future Paper", summary="Too late.", published="2024-01-01"),
        ]))

    ledger = MatchedLedger(MatchedLimits())
    retrieval = Retrieval(
        Request("fixture", "deepscholar", "OPAQUE", "2024-01-01", 0,
                blocked_urls=("https://arxiv.org/abs/2001.00099",)),
        ledger, client=httpx.Client(transport=httpx.MockTransport(transport)),
        sleep=lambda _: None, clock=lambda: 0,
    )
    seeds = []
    for i in range(1, 4):
        u = f"https://arxiv.org/abs/2001.0000{i}"
        retrieval._admit(dict(url=u, title=f"Seed {i}", snippet=f"Abstract {i}", date="2020-01-01"))
        seeds.append(u)

    cocite_df = retrieval.cocitation_hop(seeds, K=24, select=lambda rows: range(len(rows)))
    assert len(openalex_calls) == 2
    assert len(arxiv_calls) == 1
    assert ledger.acquisition_queries == 1
    assert arxiv_calls[0]["id_list"] == "2001.00020,2001.00030,2001.00010"
    assert cocite_df["link"].tolist() == [
        "http://arxiv.org/abs/2001.00020",
        "http://arxiv.org/abs/2001.00010",
    ]

    # 2. Verify filter_expand_select(..., hop_seeds=8, use_cocitation=True).
    cocite_calls, audit = [], []
    cfg = Config(
        use_sem_filter=True,
        use_sem_topk=True,
        final_max_results_count=25,
        sem_topk_kwargs={},
        filter_lm=SimpleNamespace(get_completion=lambda *a, **kw: None),
    )

    def fake_cocite(seed_urls, *, K, select):
        cocite_calls.append((list(seed_urls), K))
        return frame("2001.00020").rename(columns={"url": "link", "snippet": "abstract", "date": "published"})

    pool = frame(*(f"2001.0000{i}" for i in range(1, 10)))  # 9 passing papers
    selected = filter_expand_select(
        lambda _c, d, _t: d, cfg, pool, "target method",
        SimpleNamespace(cocitation_hop=fake_cocite, facets=[]), audit,
        hop_seeds=V3_COCITE_SEEDS, use_cocitation=True,
    )
    assert len(cocite_calls) == 1
    assert len(cocite_calls[0][0]) == V3_COCITE_SEEDS == 8
    assert cocite_calls[0][1] == V3_COCITE_K == 24
    assert audit[0]["use_cocitation"] is True
    assert "2001.00020" in selected["title"].tolist()

    # 3. Verify dense outline caps at <=18 papers, includes takeaways & contrast, omits catch-all.
    many_docs = frame(*(f"2001.{10000 + i}" for i in range(22)))

    def fake_dense_completion(instruction, user_payload, response_format=None):
        return response_format(
            themes=[
                {
                    "title": "Theme A",
                    "papers": [{"paper_id": str(i), "takeaway": f"Method {i} achieves gain."} for i in range(1, 8)],
                    "contrast_with_target": "Theme A lacks adaptive scaling.",
                },
                {
                    "title": "Theme B",
                    "papers": [{"paper_id": str(i), "takeaway": f"Method {i} cuts memory."} for i in range(7, 15)],
                    "contrast_with_target": "Theme B assumes fixed grids.",
                },
                {
                    "title": "Theme C",
                    "papers": [{"paper_id": str(i), "takeaway": f"Method {i} reduces noise."} for i in range(15, 22)],
                    "contrast_with_target": "Theme C ignores latency.",
                },
            ]
        )

    dense_audit = []
    dense_cfg = Config(filter_lm=SimpleNamespace(get_completion=fake_dense_completion))
    dense_outline = build_facet_outline(
        dense_cfg, many_docs, "target method", SimpleNamespace(facets=[]), dense_audit,
        include_unassigned=False, dense=True,
    )
    assert "do not exceed 600 words total" in dense_outline
    assert "- [1] Method 1 achieves gain." in dense_outline
    assert "Contrast with target: Theme A lacks adaptive scaling." in dense_outline
    assert "- [19]" not in dense_outline  # capped at 18 total papers
    assert "Additional relevant papers" not in dense_outline
    assert dense_audit[0]["dense"] is True
    assert dense_audit[0]["assigned_count"] == V3_OUTLINE_MAX_PAPERS == 18

    # 4. Verify Settings and released_arm accept facet_mot_v3.
    s_v3 = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_v3",
    )
    assert s_v3.architecture == "facet_mot_v3"
    assert released_arm({"architecture": "facet_mot_v3"}) == "facet_mot_v3"

    s_v4 = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_v4",
    )
    assert s_v4.architecture == "facet_mot_v4"
    assert released_arm({"architecture": "facet_mot_v4"}) == "facet_mot_v4"

    s_v4_no = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_v4_no_outline",
    )
    assert s_v4_no.architecture == "facet_mot_v4_no_outline"
    assert released_arm({"architecture": "facet_mot_v4_no_outline"}) == "facet_mot_v4_no_outline"

    s_v5 = Settings(
        model="openai/Qwen/Qwen3.5-122B-A10B",
        api_base="http://127.0.0.1:8000/v1",
        search_mode="recursive",
        max_tokens_per_call=4096,
        max_context_tokens=40960,
        enable_web_search=False,
        search_steps=2,
        queries_per_step=2,
        results_per_query=50,
        final_sources=30,
        architecture="facet_mot_v5",
    )
    assert s_v5.architecture == "facet_mot_v5"
    assert released_arm({"architecture": "facet_mot_v5"}) == "facet_mot_v5"


def test_v5_outline_is_task_neutral_and_preserves_prior_background():
    audit = []
    docs = frame("AlphaPaper", "BetaPaper")

    class FakeLM:
        def get_completion(self, instruction, payload, response_format=None):
            assert "Related Works" not in instruction
            return response_format(themes=[{
                "title": "Mechanisms and Outcomes",
                "summary": "Both papers compare mechanism efficiency.",
                "paper_ids": ["1", "2"],
            }])

    configs = SimpleNamespace(filter_lm=FakeLM())
    retrieval = SimpleNamespace(facets=[{"facet": "efficiency"}])
    outline = build_facet_outline(
        configs,
        docs,
        "Compare EK vs PKP",
        retrieval,
        audit,
        include_unassigned=False,
        task_neutral=True,
        prior_background="Round 1+2 finding X",
    )
    assert "Related Works" not in outline
    assert "Planned thematic structure (cover each theme thoroughly" in outline
    assert "Key findings from earlier search rounds" in outline
    assert "Round 1+2 finding X" in outline
    assert audit[-1]["task_neutral"] is True
    assert audit[-1]["prior_background_chars"] == len("Round 1+2 finding X")


def test_gateway_tokenize_retries_transient_remote_protocol_error():
    import httpx
    from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
    from experiments.deepscholar_baseline.gateway import ModelGateway

    tok_attempts = 0

    def backend(request):
        nonlocal tok_attempts
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "fixture", "max_model_len": 1000}]})
        if request.url.path == "/tokenize":
            tok_attempts += 1
            if tok_attempts == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return httpx.Response(200, json={"count": 12})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        })

    client = httpx.Client(transport=httpx.MockTransport(backend))
    gate = ModelGateway(
        MatchedLedger(MatchedLimits(total_model_tokens=5000, context_tokens=1000, output_tokens=100, synthesis_reserve_tokens=500)),
        "http://127.0.0.1:9/v1",
        "openai/fixture",
        "key",
        client=client,
    )
    gate.verify_backend()
    resp = gate.complete({
        "model": "openai/fixture",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
    })
    assert tok_attempts == 2
    assert resp["usage"]["total_tokens"] == 17
