"""The arXiv search tool (stubbed HTTP), page-reader knobs, and the outputs-based profile."""

import json

from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy
from mot.report import output_profile
from mot.toolkit import ToolSettings, build_leaf_tools
from mot.tools import ArxivSearchTool

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2501.00001v2</id><published>2025-01-05T00:00:00Z</published>
    <title>Before the cutoff</title><summary>Early work.</summary><author><name>A</name></author></entry>
  <entry><id>http://arxiv.org/abs/2506.09999v1</id><published>2025-06-20T00:00:00Z</published>
    <title>After the cutoff</title><summary>Later work.</summary><author><name>B</name></author></entry>
</feed>"""


async def test_arxiv_search_filters_by_cutoff_caches_and_shows_abs_links(monkeypatch):
    requests_made = []

    def fake_request(self, query, cutoff, max_results):
        requests_made.append((query, cutoff, max_results))
        return FEED

    monkeypatch.setattr(ArxivSearchTool, "_request", fake_request)
    monkeypatch.setattr(ArxivSearchTool, "MIN_INTERVAL_S", 0.0)
    tools = build_leaf_tools(ToolSettings(tool_mode="arxiv", use_browse_agent=False))
    search = tools["snippet_search"]
    state = QueryState(query_id="q", policy=ToolPolicy.build(date_cutoff="2025-06-03", allowed_hosts=["arxiv.org"]))
    with query_scope(state):
        out = await search('<call_tool name="snippet_search" limit="5">agents unique-query-1</call_tool>')
        again = await search('<call_tool name="snippet_search" limit="5">agents unique-query-1</call_tool>')
        google = await tools["google_search"]('<call_tool name="google_search">agents unique-query-1</call_tool>')

    assert [d.title for d in out.documents] == ["Before the cutoff"]
    assert out.documents[0].url == "https://arxiv.org/abs/2501.00001"
    assert [d.title for d in again.documents] == ["Before the cutoff"]
    # The repeat hit the cache; google_search (default limit 10) is a different request.
    assert requests_made == [("agents unique-query-1", "2025-06-03", 15), ("agents unique-query-1", "2025-06-03", 30)]
    assert [d.title for d in google.documents] == ["Before the cutoff"]
    shown = search.format_result(out)
    assert shown.startswith("<tool_output><snippet id=") and "arxiv.org/abs/2501.00001" in shown
    assert state.tool_calls_used() == 3 and set(state.sources.by_id) == {f"{out.call_id}-0", f"{again.call_id}-0", f"{google.call_id}-0"}


def test_reader_knobs_default_to_upstream(fake_backends):
    default = build_leaf_tools(ToolSettings(use_browse_agent=True))["browse_webpage"].tools[-1]
    fast = build_leaf_tools(ToolSettings(use_browse_agent=True, browse_agent_timeout=300,
                                         browse_agent_thinking=False))["browse_webpage"].tools[-1]
    assert default.timeout == 60 and "/no_think" not in default.agent.prompt
    assert fast.timeout == 300 and fast.agent.prompt.rstrip().endswith("/no_think")


def test_output_profile_counts_nested_answer_fallback_calls(tmp_path):
    rows = [
        {"full_traces": {"tool_calls": [{"tool_name": "google_search"}, {"tool_name": "snippet_search"}]}},
        # Upstream's answer fallback nests the search agent's whole trace as one tool call.
        {"full_traces": {"tool_calls": [{"generated_text": "...", "tool_calls": [{"tool_name": "browse_webpage"}]}]}},
    ]
    (tmp_path / "outputs.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    profile = output_profile(tmp_path)
    assert profile["queries"] == 2 and profile["tool_calls_mean"] == 1.5
    assert profile["calls_browse_webpage"] == 0.5 and profile["profile_source"] == "outputs"
