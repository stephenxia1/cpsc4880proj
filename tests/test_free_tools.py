"""The free tool setup: Semantic Scholar for both searches, crawl4ai for pages."""

import asyncio

from dr_agent.tool_interface.mcp_tools import MCPMixin

from mot.context import QueryState, query_scope
from mot.policy import ToolPolicy
from mot.toolkit import ToolSettings, build_leaf_tools
from mot.tools import BLOCKED_PAGE

FREE = dict(search_tool_name="s2-only", browse_tool_name="crawl4ai")


async def test_s2_only_serves_both_search_names_from_semantic_scholar(fake_backends):
    tools = build_leaf_tools(ToolSettings(use_browse_agent=False, **FREE))
    with query_scope(QueryState(query_id="q")):
        for name in ("google_search", "snippet_search"):
            await tools[name](f'<call_tool name="{name}">solar</call_tool>')
    assert [t for t, _ in fake_backends["mcp"]] == ["semantic_scholar_snippet_search"] * 2


async def test_crawl4ai_pages_reach_the_reader_and_filter_by_each_querys_question(fake_backends):
    tools = build_leaf_tools(ToolSettings(use_browse_agent=True, **FREE))
    browse = tools["browse_webpage"]

    async def fetch(question):
        with query_scope(QueryState(query_id=question, problem=question)):
            return await browse('<call_tool name="browse_webpage">https://example.com/solar</call_tool>')

    a, b = await asyncio.gather(fetch("question A"), fetch("question B"))
    assert "Solar grew 30%" in browse.format_result(a)  # the page reader's text
    sent = [p for t, p in fake_backends["mcp"] if t == "crawl4ai_fetch_webpage_content"]
    assert sorted(p["bm25_query"] for p in sent) == ["question A", "question B"]


async def test_redirect_to_blocked_article_is_caught_by_the_page_text(fake_backends, monkeypatch):
    title = "The Land Finance Transformation of Local Governments"

    async def landing(self, tool_name, params):
        return {"success": True, "url": params["url"], "markdown": f"# {title}\n\nLeaked article text."}

    monkeypatch.setattr(MCPMixin, "_execute_mcp_call", landing)
    browse = build_leaf_tools(ToolSettings(use_browse_agent=True, **FREE))["browse_webpage"]
    with query_scope(QueryState(query_id="q", problem="p", policy=ToolPolicy.build(blocked_titles=[title]))):
        out = await browse('<call_tool name="browse_webpage">https://doi.org/10.1000/xyz</call_tool>')
    shown = browse.format_result(out)
    assert BLOCKED_PAGE in shown and "Leaked" not in shown


async def test_crawl4ai_cache_keeps_only_successful_fetches(monkeypatch):
    from dr_agent.mcp_backend.local import crawl4ai_fetcher as c4

    from mot import mcp_server

    calls = []

    async def fake_fetch(url, query=None, **kwargs):
        calls.append(url)
        ok = not url.endswith("/fails")
        return c4.Crawl4AiResult(url=url, success=ok, markdown="page" if ok else "", error=None if ok else "timeout")

    monkeypatch.setattr(c4, "fetch_markdown", fake_fetch)
    mcp_server.cache_crawl4ai()
    unique = f"https://example.com/{asyncio.get_running_loop().time()}"
    for _ in range(2):
        assert (await c4.fetch_markdown(unique, query="q")).markdown == "page"
        assert not (await c4.fetch_markdown(unique + "/fails", query="q")).success
    assert calls == [unique, unique + "/fails", unique + "/fails"]  # success cached, failure retried


async def test_openalex_rebuilds_abstracts_caches_and_does_not_cache_failures(monkeypatch):
    from mot.tools import OpenAlexSearchTool, parse_openalex_work

    work = {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/x", "display_name": "A  Title",
            "publication_year": 2020, "primary_location": {"source": {"display_name": "Some Journal"}},
            "abstract_inverted_index": {"world": [1], "hello": [0], "again": [2]}}
    assert parse_openalex_work(work) == {"title": "A Title", "url": "https://doi.org/10.1/x",
                                         "snippet": "2020 · Some Journal\nhello world again"}
    calls = []

    def fake_request(self, query, limit, years=None):
        calls.append(query)
        if "budget" in query:
            raise RuntimeError("429 daily budget exceeded")
        return [parse_openalex_work(work)]

    monkeypatch.setattr(OpenAlexSearchTool, "_request", fake_request)
    tools = build_leaf_tools(ToolSettings(use_browse_agent=False, search_tool_name="openalex", browse_tool_name="crawl4ai"))
    search = tools["snippet_search"]
    unique = f"q{asyncio.get_running_loop().time()}"
    with query_scope(QueryState(query_id="q")):
        a = await search(f'<call_tool name="snippet_search">{unique}</call_tool>')
        b = await search(f'<call_tool name="snippet_search">{unique}</call_tool>')
        c = await search(f'<call_tool name="snippet_search">{unique} budget</call_tool>')
        d = await search(f'<call_tool name="snippet_search">{unique} budget</call_tool>')
    assert a.documents[0].url == "https://doi.org/10.1/x" and b.documents[0].title == "A Title"
    assert "Query failed" in c.error and "Query failed" in d.error
    assert calls == [unique, f"{unique} budget", f"{unique} budget"]  # success cached, failure not


def test_openalex_query_cleanup_matches_s2_semantics():
    from mot.tools import clean_openalex_query, openalex_year_filter

    # quoted queries were exact-phrase searches on OpenAlex and came back empty
    assert clean_openalex_query('"placental abruption BMI categories"', {}) == ("placental abruption BMI categories", {})
    assert clean_openalex_query("d' estimates vision limit=3", {}) == ("d' estimates vision", {"limit": "3"})
    assert clean_openalex_query("x year=2020-2024 limit=5", {"limit": "8"}) == ("x", {"limit": "8", "year": "2020-2024"})
    assert [openalex_year_filter(y) for y in ("2024", "2022-2025", "2020-", "-2019", "", None, "soon")] == \
        ["2024", "2022-2025", ">2019", "<2020", None, None, None]


async def test_openalex_retries_an_empty_search_as_an_or_of_its_terms(monkeypatch):
    from mot.tools import OpenAlexSearchTool, openalex_any_terms

    assert openalex_any_terms("kelp (broth) NOT kelp") == "kelp OR broth OR not"
    assert openalex_any_terms("kelp kelp") is None
    calls = []

    def fake_request(self, query, limit, years=None):
        calls.append(query)
        return [{"title": "T", "url": "https://x.org/1", "snippet": "s"}] if " OR " in query else []

    monkeypatch.setattr(OpenAlexSearchTool, "_request", fake_request)
    search = build_leaf_tools(ToolSettings(use_browse_agent=False, search_tool_name="openalex", browse_tool_name="crawl4ai"))["snippet_search"]
    unique = f"q{asyncio.get_running_loop().time()}"
    with query_scope(QueryState(query_id="q")):
        hit = await search(f'<call_tool name="snippet_search">{unique} broth</call_tool>')
        miss = await search(f'<call_tool name="snippet_search">{unique}</call_tool>')
    assert hit.documents[0].url == "https://x.org/1" and calls[:2] == [f"{unique} broth", f"{unique.lower()} OR broth"]
    assert "No results" in miss.error and calls[2:] == [unique]  # one term: nothing to widen
