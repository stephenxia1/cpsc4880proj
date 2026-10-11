"""Builds the leaf tools (google_search, snippet_search, browse_webpage) for a run.

Mirrors AutoReasonSearchWorkflow.setup_components in DR Tulu's auto_search_sft.py, so a
single agent built from these tools behaves like the paper's evaluation setup, with every
leaf tool wrapped in PolicyTool.
"""

from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Union

from dr_agent.client import DocumentToolOutput
from dr_agent.tool_interface.base import BaseTool
from dr_agent.tool_interface.mcp_tools import (
    Crawl4AIBrowseTool,
    JinaBrowseTool,
    SemanticScholarSnippetSearchTool,
    SerperSearchTool,
)

from . import context, endpoints, upstream
from .tools import TOOL_PARSER, ArxivSearchTool, GatedChain, OpenAlexSearchTool, PolicyTool, label_pages

LEAF_TOOLS = ("google_search", "snippet_search", "browse_webpage")


@dataclass
class ToolSettings:
    # "default": Serper / Semantic Scholar / Jina, as in the DR Tulu paper.
    # "arxiv": both search names served by date-limited arXiv search (DeepScholar-Bench).
    tool_mode: str = "default"
    # Search backends in default mode, with DR Tulu's names for them:
    #   "s2":      snippet_search on Semantic Scholar, google_search on Serper (the paper)
    #   "serper":  both on Serper (the repo's default)
    #   "s2-only": both on Semantic Scholar; needs only a free S2 key, no Serper
    #   "openalex": both on OpenAlex abstracts; no key needed (~100 searches a day, ~1,000
    #               with a free OPENALEX_API_KEY). A stand-in until the S2 key arrives.
    search_tool_name: str = "s2"
    # Page fetching: "jina" (the paper's eval, needs a Jina key) or "crawl4ai" (a local
    # headless browser, free; what DR Tulu was trained with).
    browse_tool_name: str = "jina"
    number_documents_to_search: int = 10
    search_timeout: int = 180
    browse_timeout: int = 180
    # crawl4ai only; the values upstream's workflow passes.
    browse_max_pages_to_fetch: int = 10
    browse_context_char_length: int = 6000
    # The paper's eval script turns on the page reader: a second model cleans each fetched
    # page against the question before the agent sees it.
    use_browse_agent: bool = True
    browse_model: str = "qwen3"
    browse_agent_max_tokens: int = 32000
    browse_agent_temperature: float = 0.3
    # Throughput knobs, upstream values by default. Past the timeout the page reader fails
    # and the agent sees no page at all (report column browse_failed). Qwen3 thinks before
    # it cleans a page unless told /no_think, which is most of the reader's time.
    browse_agent_timeout: int = 60
    browse_agent_thinking: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ToolSettings":
        known = {f.name for f in fields(cls)}
        unknown = set(data or {}) - known
        if unknown:
            raise ValueError(f"Unknown tool settings: {sorted(unknown)}")
        return cls(**(data or {}))


def _reader_agent(client, thinking: bool = True):
    """DR Tulu's page reader, reading the question from the current query.

    Upstream stores the question on the shared agent object before each query, so with
    concurrent queries a page can be cleaned against another query's question.
    """
    up = upstream.auto_search()
    prompt = up.WebPageReaderAgentV2.prompt + ("" if thinking else "\n/no_think")

    class QueryAwareReader(up.WebPageReaderAgentV2):
        def preprocess_input(self, documents: Union[str, Any]) -> Dict[str, str]:
            state = context.current()
            question = state.problem if state is not None and state.problem else self.question
            assert question is not None, "Question is not set"
            # Same document formatting as WebPageReaderAgentV2.preprocess_input.
            if isinstance(documents, DocumentToolOutput):
                doc_str = "\n".join(
                    d.simple_stringify()[: 32000 * 4 // len(documents.documents)]
                    for d in documents.documents
                )
            elif hasattr(documents, "output"):
                doc_str = documents.output
            else:
                doc_str = documents if isinstance(documents, str) else str(documents)
            return {"question": question, "document": doc_str}

    return QueryAwareReader(client=client, prompt=prompt)


class QueryAwareCrawl4AI(Crawl4AIBrowseTool):
    """crawl4ai keeps the parts of a page that match the question (a BM25 filter). Upstream's
    workflow writes the question onto the shared tool before each query, so concurrent
    queries can filter pages by each other's questions; read it from the current query."""

    @property
    def bm25_query(self) -> Optional[str]:
        state = context.current()
        return state.problem if state is not None and state.problem else self._bm25_query

    @bm25_query.setter
    def bm25_query(self, value: Optional[str]) -> None:
        self._bm25_query = value


def build_leaf_tools(settings: ToolSettings, label_browsed_pages: bool = False) -> Dict[str, BaseTool]:
    """label_browsed_pages: give the page reader's output a <webpage id=...> so it can be
    cited (the harness needs this; upstream's single agent shows the cleaned page unlabelled)."""
    port = endpoints.mcp_port()
    mcp = dict(transport_type="StreamableHttpTransport", mcp_port=port)
    n = settings.number_documents_to_search

    if settings.tool_mode == "arxiv":
        snippet = ArxivSearchTool(name="snippet_search", number_documents_to_search=n)
        google = ArxivSearchTool(name="google_search", number_documents_to_search=n)
    elif settings.tool_mode == "default":
        def s2(name):
            return SemanticScholarSnippetSearchTool(
                tool_parser=TOOL_PARSER, number_documents_to_search=n,
                timeout=settings.search_timeout, name=name, **mcp,
            )

        def serper(name):
            return SerperSearchTool(
                tool_parser=TOOL_PARSER, number_documents_to_search=n,
                timeout=settings.search_timeout, name=name, **mcp,
            )

        def openalex(name):
            return OpenAlexSearchTool(name=name, number_documents_to_search=n)

        backends = {"s2": (s2, serper), "serper": (serper, serper), "s2-only": (s2, s2), "openalex": (openalex, openalex)}
        if settings.search_tool_name not in backends:
            raise ValueError(f"search_tool_name must be one of {sorted(backends)}, got {settings.search_tool_name!r}")
        snippet_backend, google_backend = backends[settings.search_tool_name]
        snippet, google = snippet_backend("snippet_search"), google_backend("google_search")
    else:
        raise ValueError(f"tool_mode must be 'default' or 'arxiv', got {settings.tool_mode!r}")

    if settings.browse_tool_name == "jina":
        fetch = JinaBrowseTool(tool_parser=TOOL_PARSER, timeout=settings.browse_timeout, name="browse_webpage", **mcp)
    elif settings.browse_tool_name == "crawl4ai":
        fetch = QueryAwareCrawl4AI(
            tool_parser=TOOL_PARSER, max_pages_to_fetch=settings.browse_max_pages_to_fetch,
            timeout=settings.browse_timeout, name="browse_webpage",
            context_chars=settings.browse_context_char_length, **mcp,
        )
    else:
        raise ValueError(f"browse_tool_name must be 'jina' or 'crawl4ai', got {settings.browse_tool_name!r}")
    if settings.use_browse_agent:
        reader = _reader_agent(endpoints.client(settings.browse_model), settings.browse_agent_thinking).as_tool(
            max_tokens=settings.browse_agent_max_tokens,
            temperature=settings.browse_agent_temperature,
            timeout=settings.browse_agent_timeout,
        )
        browse = GatedChain(
            [PolicyTool(fetch, kind="browse", gated=True), reader],
            name="browse_webpage",
            tool_parser=TOOL_PARSER,
            output_formatting=label_pages if label_browsed_pages else "last",
        )
    else:
        browse = PolicyTool(fetch, kind="browse")

    return {
        "snippet_search": PolicyTool(snippet, kind="search"),
        "google_search": PolicyTool(google, kind="search"),
        "browse_webpage": browse,
    }
