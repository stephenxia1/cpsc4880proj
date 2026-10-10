"""Regression tests for the second review round."""

import json

from dr_agent.tool_interface.mcp_tools import MCPMixin

from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy
from mot.report import by_system, output_profile
from mot.toolkit import ToolSettings, build_leaf_tools
from mot.tools import BLOCKED_PAGE

BLOCKED_TITLE = "The Land Finance Transformation of Local Governments"


async def test_page_blocked_after_fetch_is_refused_visibly(fake_backends, monkeypatch):
    """A link that lands on the blocked article (e.g. a DOI redirect) is caught by the page
    title after the fetch; the agent must be told, not shown nothing."""

    async def redirecting_fetch(self, tool_name, params):
        return {"success": True, "content": "Leaked article text.", "title": f"{BLOCKED_TITLE} | Some Journal"}

    monkeypatch.setattr(MCPMixin, "_execute_mcp_call", redirecting_fetch)
    browse = build_leaf_tools(ToolSettings(use_browse_agent=True))["browse_webpage"]
    state = QueryState(query_id="q", problem="p", policy=ToolPolicy.build(blocked_titles=[BLOCKED_TITLE]))
    with query_scope(state):
        out = await browse('<call_tool name="browse_webpage">https://doi.org/10.1000/xyz</call_tool>')
    shown = browse.format_result(out)
    assert out.called and BLOCKED_PAGE in shown and "Leaked" not in shown
    assert not [e for e in state.tracer.events if e["kind"] == "chain_failed"]


async def test_tool_exception_becomes_an_error_the_agent_reads(fake_backends, monkeypatch):
    async def failing(self, tool_name, params):
        raise RuntimeError("Serper returned 503 after retries")

    monkeypatch.setattr(MCPMixin, "_execute_mcp_call", failing)
    search = build_leaf_tools(ToolSettings(use_browse_agent=False))["google_search"]
    state = QueryState(query_id="q")
    with query_scope(state):
        out = await search('<call_tool name="google_search">solar</call_tool>')
    assert out.called and "Query failed" in search.format_result(out) and "503" in out.error
    assert state.tracer.events[0]["error"].startswith("Query failed")


def test_title_block_matches_a_suffixed_title():
    policy = ToolPolicy.build(blocked_titles=[BLOCKED_TITLE])
    assert policy.is_blocked("https://any.org", title=f"{BLOCKED_TITLE.upper()} - ScienceDirect")
    assert not policy.is_blocked("https://any.org", title="Land finance in other countries")


def test_by_system_unions_columns_and_fills_profile_zeros():
    rows = [
        {"run_id": "researchqa__s__r0", "benchmark": "researchqa", "system": "s", "replicate": 0,
         "queries": 10, "refused_policy": 0.4},
        {"run_id": "researchqa__s__r1", "benchmark": "researchqa", "system": "s", "replicate": 1,
         "queries": 10, "coverage": 50.0},
        {"run_id": "researchqa__s__r2", "benchmark": "researchqa", "system": "s", "replicate": 2,
         "queries": 10, "coverage": 54.0},
    ]
    [summary] = by_system(rows)
    assert summary["refused_policy"] == round(0.4 / 3, 3)  # absent means 0
    assert summary["coverage"] == 52.0 and summary["coverage_n"] == 2  # r0 not scored yet


def test_output_stats_measure_citation_health(tmp_path):
    from mot.report import output_stats

    rows = [
        {"meta": {"latency_s": 10}, "sources": {"aaaaaaaa-0": {}},
         "final_response": 'A <cite id="aaaaaaaa-0,a1b2c3d4-0">claim</cite>.'},  # second id copied from the prompt example
        {"meta": {"latency_s": 20}, "sources": {}, "final_response": "No citations at all."},
    ]
    (tmp_path / "outputs.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    stats = output_stats(tmp_path)
    assert stats == {"latency_mean_s": 15, "cites_per_answer": 0.5, "cited_ids_valid": 0.5, "answers_without_cites": 0.5}


def test_official_profile_excludes_over_limit_attempts(tmp_path):
    calls = [{"tool_name": "google_search", "error": ""}] * 10 + [
        {"tool_name": "google_search", "error": "exceed allowed tool call requests"}] * 3
    (tmp_path / "outputs.jsonl").write_text(json.dumps({"full_traces": {"tool_calls": calls}}))
    profile = output_profile(tmp_path)
    assert profile["tool_calls_mean"] == 10 and profile["refused_over_limit"] == 3
