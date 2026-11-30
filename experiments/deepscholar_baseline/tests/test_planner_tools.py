import asyncio
import importlib
import json
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError
import yaml

from experiments.deepscholar_baseline import planner_tools as planner
from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.integration import Request, Settings
from experiments.deepscholar_baseline.runtime import load_runtime, run_guarded
from .test_comparison import MatchedBackend, ROOT
from .test_end_to_end import tokenizer
from .test_tool_search import transport


def test_schema_limits_tools_seed_ids_and_fixed_slots():
    search = {"tool": "arxiv_search", "query": "opaque"}
    hop = {"tool": "citation_hop", "source_id": "S1"}
    read = {**hop, "tool": "read_fulltext"}
    no_seeds = planner.plan_schema({}, "planner_tools")
    with pytest.raises(ValidationError):
        no_seeds(first=hop, second=search)
    adaptive = planner.plan_schema({"S1": {}}, "planner_tools")
    with pytest.raises(ValidationError):
        adaptive(first={**hop, "source_id": "invented"}, second=search)
    assert adaptive(first=hop, second=read)
    assert "fallback_query" not in json.dumps(adaptive.model_json_schema())
    with pytest.raises(ValidationError):
        adaptive(first={**hop, "fallback_query": "unnecessary"}, second=search)
    fixed = planner.plan_schema({"S1": {}}, "planner_fixed")
    assert fixed(first=hop, second=read)
    with pytest.raises(ValidationError):
        fixed(first=read, second=hop)
    keyword = planner.plan_schema({"S1": {}}, "planner_keyword")
    with pytest.raises(ValidationError):
        keyword(first=hop, second=search)


def test_catalog_ranks_full_pool_keeps_stable_ids_and_does_not_mutate_sources():
    rows = {
        str(i): {"url": f"https://arxiv.org/abs/2001.{i:05d}",
                 "title": "Unrelated subject", "snippet": "No matching terminology."}
        for i in range(35)
    }
    rows["35"] = {"url": "https://arxiv.org/abs/2001.00035",
                  "title": "Spectral imaging calibration", "snippet": "Optical instrument."}
    rows["36"] = {"url": "https://arxiv.org/abs/2001.00036",
                  "title": "Other work", "snippet": "Background. " * 100 + "Spectral imaging."}
    retrieval = SimpleNamespace(sources=rows, fulltext={})
    before = json.dumps(rows)
    catalog = planner.source_catalog(retrieval, "How does spectral imaging work?")
    assert list(catalog) == ["S36", "S37"]
    assert "spectral" not in catalog["S37"]["abstract"].lower()
    assert json.dumps(rows) == before
    assert planner.source_catalog(retrieval, "unmatchedword") == {}
    # Stable IDs come from original positions, not rank within a question.
    assert "S36" in planner.source_catalog(retrieval, "optical instrument")


def test_catalog_caps_positive_matches_at_ten_deterministically():
    rows = {str(i): {"url": f"https://arxiv.org/abs/2001.{i:05d}",
                     "title": "Spectral imaging", "snippet": "Identical abstract."}
            for i in range(20)}
    retrieval = SimpleNamespace(sources=rows, fulltext={})
    assert list(planner.source_catalog(retrieval, "spectral imaging")) == [
        f"S{i + 1}" for i in range(10)]


@pytest.fixture
def harness(monkeypatch):
    load_runtime(ROOT / "third_party/deepscholar-bench", ROOT / ".cache/deepscholar-overlays")
    native = importlib.import_module("deepscholar_base.search.recursive_search")
    retrieval = SimpleNamespace(sources={}, fulltext={})
    summaries, planner_inputs, searches = [], [], []
    state = {"round": 0}

    def acquire(_retrieval, query):
        searches.append(query)
        url = f"https://arxiv.org/abs/2001.0000{1 if query == 'a' else 2}"
        row = dict(url=url, title=query, snippet="Original abstract.", date="2020-01-01")
        retrieval.sources[url.removeprefix("https://")] = row
        return pd.DataFrame([{**row, "query": query, "context": f"{query}[{url}]: Original abstract."}])

    async def original_acquire(instruction, topic, background, corpuses, configs, cutoff):
        state["round"] += 1
        queries = ["a", "b"] if state["round"] == 1 else ["c", "d"]
        return queries, pd.concat([acquire(retrieval, q) for q in queries], ignore_index=True)

    async def summary(topic, docs, instruction, background, **kwargs):
        summaries.append(docs.copy())
        return f"background-{len(summaries)}"

    actions = [
        {"tool": "arxiv_search", "query": "c"},
        {"tool": "arxiv_search", "query": "d"},
    ]

    def completion(instruction, user, response_format):
        planner_inputs.append((instruction, user))
        return response_format(first=actions[0], second=actions[1])

    configs = SimpleNamespace(
        num_search_steps=2, num_search_queries_per_step_per_corpus=2, enable_web_search=False,
        search_lm=SimpleNamespace(get_completion=completion),
        logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None),
    )
    monkeypatch.setattr(native, "_multiquery_search", original_acquire)
    monkeypatch.setattr(native, "generate_section_summary", summary)
    monkeypatch.setattr(planner, "acquire", acquire)
    return SimpleNamespace(native=native, retrieval=retrieval, summaries=summaries,
                           inputs=planner_inputs, searches=searches, actions=actions,
                           configs=configs, state=state, original_acquire=original_acquire,
                           original_summary=summary)


def run(harness, mode="planner_tools"):
    audit = []
    result = asyncio.run(planner.planner_search(
        harness.configs, "Original abstract", None, harness.retrieval,
        MatchedLedger(MatchedLimits()), audit, mode=mode,
    ))
    assert harness.native._multiquery_search is harness.original_acquire
    assert harness.native.generate_section_summary is harness.original_summary
    return result, audit


def test_search_only_matches_native_loop_given_identical_queries(harness):
    baseline = asyncio.run(harness.native.recursive_search(harness.configs, "Original abstract"))
    harness.state["round"] = 0
    harness.summaries.clear()
    harness.retrieval.sources.clear()
    result, audit = run(harness, "planner_keyword")
    assert result[0] == baseline[0] == ["a", "b", "c", "d"]
    pd.testing.assert_frame_equal(result[1], baseline[1])
    assert result[2] == baseline[2]
    assert len(harness.summaries) == 2
    assert "background-1" in harness.inputs[0][1]
    assert len(audit) == 4


def test_augmented_hop_replaces_only_last_native_search(harness, monkeypatch):
    import experiments.deepscholar_baseline.augmented_hop as hop

    async def generate(question, background, instruction, cutoff, configs):
        assert background == "background-1"
        return ["c", "d"]

    async def search(configs, queries, count, corpuses, *, end_date):
        assert queries == ["c"]
        return planner.acquire(harness.retrieval, queries[0])

    def augment(cfg, question, background, catalog, retrieval, audit):
        assert harness.searches == ["a", "b", "c"]
        assert any(x["title"] == "c" for x in catalog.values())
        audit.append({"executed_tool": "augmented_hop"})
        return None

    harness.configs.per_query_max_search_results_count = 50
    monkeypatch.setattr(harness.native, "_generate_queries", generate)
    monkeypatch.setattr(harness.native, "_safe_lotus_async_search", search)
    monkeypatch.setattr(hop, "augmented_hop", augment)
    (queries, frame, background), audit = run(harness, planner.AUGMENTED)
    assert queries == ["a", "b", "c"]
    assert len(frame) == 2
    assert background == "background-2"
    assert audit[-1]["executed_tool"] == "augmented_hop"


def test_round_two_prompt_is_acquisition_not_query_generation(harness):
    run(harness)
    instruction = harness.inputs[0][0]
    assert instruction.strip().startswith("You are planning evidence acquisition")
    assert "Generate 2 distinct arXiv search queries" not in instruction
    assert "expert technical writer generating targeted search queries" not in instruction
    assert "{end_date}" not in instruction
    assert "not on a preferred tool" in instruction
    assert "fallback_query" not in instruction
    for tool in ("arxiv_search", "citation_hop", "read_fulltext"):
        assert tool in instruction


def test_fulltext_reaches_native_summary_and_final_docs_without_abstract_rewrite(harness, monkeypatch):
    harness.actions[:] = [
        {"tool": "citation_hop", "source_id": "S1"},
        {"tool": "read_fulltext", "source_id": "S1"},
    ]
    monkeypatch.setattr(planner, "acquire_hop", lambda *a: pd.DataFrame())

    def read(retrieval, url, candidates):
        retrieval.fulltext[url.removeprefix("https://")] = "Bounded full-text result."
        return pd.DataFrame([retrieval.sources[url.removeprefix("https://")]])

    monkeypatch.setattr(planner, "acquire_fulltext", read)
    result, audit = run(harness)
    assert len(harness.summaries) == 2
    for frame in (harness.summaries[-1], result[1]):
        source = frame[frame["title"] == "a"].iloc[0]
        assert source["snippet"] == "Original abstract."
        assert "Bounded full-text result." in source["context"]
        assert source["url"] in source["context"]
    assert audit[-1]["new_excerpt_chars"] > 0


def test_duplicate_search_does_not_terminate_remaining_slots(harness):
    harness.actions[0] = {"tool": "arxiv_search", "query": "a"}
    _, audit = run(harness)
    assert audit[2]["skipped"] == "duplicate_search"
    assert audit[3]["executed_tool"] == "arxiv_search"
    assert harness.searches == ["a", "b", "d"]
    assert len(harness.summaries) == 2


def test_duplicate_seed_is_skipped_without_a_backup_search(harness, monkeypatch):
    harness.actions[:] = [
        {"tool": "citation_hop", "source_id": "S1"},
        {"tool": "citation_hop", "source_id": "S1"},
    ]
    monkeypatch.setattr(planner, "acquire_hop", lambda *a: pd.DataFrame())
    _, audit = run(harness)
    assert audit[-1]["skipped"] == "duplicate_seed_action"
    assert audit[-1]["executed_tool"] is None
    assert harness.searches == ["a", "b"]
    assert len(harness.summaries) == 2


def test_invalid_plan_is_not_swallowed_by_native_search(harness):
    harness.actions[0] = {"tool": "read_fulltext", "source_id": "invented"}
    with pytest.raises(ValidationError):
        run(harness)
    assert harness.native._multiquery_search is harness.original_acquire
    assert harness.native.generate_section_summary is harness.original_summary


class PlannerBackend(MatchedBackend):
    def __call__(self, request):
        response = super().__call__(request)
        if request.method != "POST" or request.url.path == "/tokenize":
            return response
        body = json.loads(request.content)
        fmt = json.dumps(body.get("response_format", {}))
        data = response.json()
        if '"queries"' in fmt:
            content = {"queries": ["opaque_A", "opaque_B"]}
        elif '"first"' in fmt:
            keyword = '"source_id"' not in fmt
            content = {
                "first": ({"tool": "arxiv_search", "query": "opaque_C"} if keyword else
                          {"tool": "citation_hop", "source_id": "S1"}),
                "second": ({"tool": "arxiv_search", "query": "opaque_D"} if keyword else
                           {"tool": "read_fulltext", "source_id": "S1"}),
            }
        else:
            return response
        data["choices"][0]["message"]["content"] = json.dumps(content)
        return httpx.Response(200, json=data)


@pytest.mark.parametrize("mode", ["planner_tools", "planner_keyword", "planner_fixed"])
def test_planner_arms_native_pipeline(tmp_path, mode):
    settings = Settings(**yaml.safe_load(
        (ROOT / f"configs/deepscholar_baseline/matched_{mode}.yaml").read_text()))
    backend = PlannerBackend()
    output = tmp_path / mode
    outcome = asyncio.run(run_guarded(
        Request("fixture", "researchqa", "OPAQUE", original_id="fixture"),
        settings, MatchedLimits(), ROOT / "third_party/deepscholar-bench",
        ROOT / ".cache/deepscholar-overlays", output, tokenizer=tokenizer(),
        model_key="local", model_client=httpx.Client(transport=httpx.MockTransport(backend)),
        retrieval_client=httpx.Client(transport=httpx.MockTransport(transport)),
    ))
    assert outcome["status"] == "completed", outcome
    audit = json.loads((output / "profile-metrics.json").read_text())["comparison_audit"]
    assert [e["executed_tool"] for e in audit] == (
        ["arxiv_search"] * 4 if mode == "planner_keyword" else
        ["arxiv_search", "arxiv_search", "citation_hop", "read_fulltext"])
    assert json.loads((output / "resources.json").read_text())["acquisition_queries"] == 4
    assert json.loads((output / "source-findings.json").read_text()) == []
    if mode != "planner_keyword":
        assert any("Full-Text Evidence" in row["context"]
                   for row in json.loads((output / "sources.json").read_text()))
    planner_calls = [c for c in backend.calls if any(
        key in json.dumps(c.get("response_format", {})) for key in ('"queries"', '"first"'))]
    assert len(planner_calls) == 2
