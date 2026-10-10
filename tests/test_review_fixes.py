"""Regression tests for defects found in review."""

import asyncio
import time

import pytest
from dr_agent.client import LLMToolClient

from conftest import agent_turns, needs_upstream
from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy
from mot.toolkit import ToolSettings, build_leaf_tools


@needs_upstream()
async def test_single_agent_survives_exceeding_max_tool_calls(fake_backends, monkeypatch):
    """The client builds the over-limit output with tool._create_error_output; upstream's
    workflow then reads .documents on it."""
    from mot.systems.single import SingleAgentSystem

    async def always_search(self, prompt, stop_sequences=None, **kwargs):
        turns = agent_turns(prompt).count("</tool_output>")
        if turns < 3:
            return f'<call_tool name="google_search">query {turns}</call_tool>'
        return "<answer>done</answer>"

    monkeypatch.setattr(LLMToolClient, "_generate_single_response_vllm", always_search)
    system = SingleAgentSystem({"model": "drtulu", "max_tool_calls": 1, "tools": {"use_browse_agent": False}}, "default")
    with query_scope(QueryState(query_id="q", problem="p")):
        result = await system("p", "researchqa")
    assert result["final_response"] == "done"
    assert result["total_failed_tool_calls"] == 2  # the two calls over the limit


async def test_fully_blocked_results_do_not_leak(fake_backends):
    tools = build_leaf_tools(ToolSettings(use_browse_agent=False))
    policy = ToolPolicy.build(blocked_urls=["https://example.com/solar", "https://blocked.example.org/source"])
    with query_scope(QueryState(query_id="q", policy=policy)):
        out = await tools["google_search"]('<call_tool name="google_search">solar</call_tool>')
    shown = tools["google_search"].format_result(out)
    assert "Leaked rubric text" not in shown and "Solar grew" not in shown
    assert "No results found" in shown


async def test_partially_blocked_results_rebuild_text(fake_backends):
    tools = build_leaf_tools(ToolSettings(use_browse_agent=False))
    policy = ToolPolicy.build(blocked_urls=["https://blocked.example.org/source"])
    with query_scope(QueryState(query_id="q", policy=policy)):
        out = await tools["google_search"]('<call_tool name="google_search">solar</call_tool>')
    assert "Leaked rubric text" not in out.output and "Solar grew" in out.output


async def test_browse_refusal_reaches_the_model_with_page_reader_on(fake_backends):
    browse = build_leaf_tools(ToolSettings(use_browse_agent=True))["browse_webpage"]
    state = QueryState(query_id="q", problem="p", budget_total=1,
                       policy=ToolPolicy.build(blocked_urls=["https://blocked.example.org/source"]))
    with query_scope(state):
        blocked = await browse('<call_tool name="browse_webpage">https://blocked.example.org/source</call_tool>')
        ok = await browse('<call_tool name="browse_webpage">https://example.com/solar</call_tool>')
        over = await browse('<call_tool name="browse_webpage">https://example.com/other</call_tool>')
    assert blocked.called and "not available" in browse.format_result(blocked)
    assert ok.called and "Solar grew 30%" in browse.format_result(ok)  # the page reader's text
    assert over.called and "Exceed allowed" in browse.format_result(over)
    assert state.tool_calls_used() == 1
    assert [e.get("refused") for e in state.tracer.events] == ["policy", None, "budget"]


async def test_harness_labels_browsed_pages_so_they_can_be_cited(fake_backends):
    browse = build_leaf_tools(ToolSettings(use_browse_agent=True), label_browsed_pages=True)["browse_webpage"]
    state = QueryState(query_id="q", problem="p")
    with query_scope(state):
        out = await browse('<call_tool name="browse_webpage">https://example.com/solar</call_tool>')
    shown = browse.format_result(out)
    [source_id] = list(state.sources.by_id)
    assert f"<webpage id={source_id}>" in shown and "URL: https://example.com/solar" in shown
    assert state.sources.get(source_id)["text"].startswith("Solar grew 30%")  # what the agent saw


async def test_mcp_server_runs_sync_tools_concurrently(monkeypatch):
    from fastmcp import Client, FastMCP
    from fastmcp.tools.tool import FunctionTool

    from mot import mcp_server

    monkeypatch.setattr(FunctionTool, "run", FunctionTool.run)  # restored after the test
    mcp_server.run_sync_tools_in_threads()
    server = FastMCP("t")

    @server.tool
    def slow(x: int) -> int:
        time.sleep(0.5)
        return x

    async with Client(server) as client:
        start = time.time()
        results = await asyncio.gather(*(client.call_tool("slow", {"x": i}) for i in range(6)))
        elapsed = time.time() - start
    assert [r.data for r in results] == list(range(6))
    assert elapsed < 1.5  # serial would take 3 s


def test_semantic_scholar_errors_are_not_cached(monkeypatch):
    from dr_agent.mcp_backend.apis import semantic_scholar_apis as s2

    from mot import mcp_server

    replies = iter([
        {"code": "429", "message": "Too Many Requests"},
        {"data": [{"snippet": {"text": "ok"}}]},
        {"error": "Internal error"},
        {"data": [{"snippet": {"text": "later"}}]},
    ])

    def fake_raw(query_params, *, offset=0, limit=10, timeout=10):
        return next(replies)

    fake_cached = lambda *a, **k: None  # noqa: E731
    fake_cached.__wrapped__ = fake_raw
    monkeypatch.setattr(s2, "search_semantic_scholar_snippets", fake_cached)
    monkeypatch.setenv("S2_MIN_INTERVAL_S", "0")
    monkeypatch.setattr(mcp_server.time, "sleep", lambda s: None)
    mcp_server.guard_semantic_scholar()
    search = s2.search_semantic_scholar_snippets

    params = s2.SemanticScholarSnippetSearchQueryParams(query=f"rate limited {time.time()}")
    assert search(params)["data"][0]["snippet"]["text"] == "ok"  # retried past the 429

    params = s2.SemanticScholarSnippetSearchQueryParams(query=f"server error {time.time()}")
    with pytest.raises(RuntimeError):
        search(params)
    assert search(params)["data"][0]["snippet"]["text"] == "later"  # the error was not cached
