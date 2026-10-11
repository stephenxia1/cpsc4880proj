"""Leaf tools (search and browse) with per-query policy, budget, tracing and source registry."""

import asyncio
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Union

import requests
from diskcache import Cache

from . import context
from .env import cache_dir
from .policy import normalize_url

from dr_agent.tool_interface.base import BaseTool
from dr_agent.tool_interface.chained_tool import ChainedTool
from dr_agent.tool_interface.data_types import Document, DocumentToolOutput, ToolOutput
from dr_agent.tool_interface.tool_parsers import ToolCallInfo

TOOL_PARSER = "v20250824"  # the <call_tool name="...">...</call_tool> format DR Tulu was trained on
REFUSED_BUDGET = "Exceed allowed tool call requests."  # same text dr_agent's client returns
BLOCKED_PAGE = "This page is not available for this task. Use a different source."


def _parse(tool: BaseTool, tool_input: Union[str, Dict[str, Any]]) -> Optional[ToolCallInfo]:
    if isinstance(tool_input, dict):
        content = tool_input.get("query") or tool_input.get("url") or ""
        params = {k: v for k, v in tool_input.items() if k not in ("query", "url")}
        return ToolCallInfo(content=content, parameters=params, start_pos=0, end_pos=len(content))
    if isinstance(tool_input, str):
        return tool.parse_call(tool_input)
    return None


def _register(state: "context.QueryState", output: ToolOutput) -> None:
    for index, doc in enumerate(getattr(output, "documents", None) or []):
        state.sources.add(
            f"{output.call_id}-{index}",
            title=doc.title or "",
            url=doc.url or "",
            text=(doc.snippet or doc.text or "")[:1500],
            tool=output.tool_name,
        )


def _refusal(tool: BaseTool, message: str, error: str) -> DocumentToolOutput:
    """A refusal the agent sees: called=True so the client appends it, documents=[] so
    upstream code that reads .documents keeps working."""
    return DocumentToolOutput(
        tool_name=tool.name, output=message, called=True, error=error,
        call_id=tool._generate_call_id(), documents=[],
    )


def admit(tool: BaseTool, kind: str, call: ToolCallInfo) -> Optional[DocumentToolOutput]:
    """Check the current query's policy and spend one unit of its budget.

    Returns a refusal to hand back to the agent, or None if the call may go ahead.
    """
    state = context.current()
    if state is None:
        return None
    query = call.content.strip()
    trace = {"tool": tool.name, "query": query[:500], "params": call.parameters}
    if kind == "browse" and not state.policy.may_browse(query):
        state.tracer.log("tool_call", refused="policy", **trace)
        return _refusal(tool, BLOCKED_PAGE, "blocked url")
    if not state.budget().try_spend():
        state.tracer.log("tool_call", refused="budget", **trace)
        return _refusal(tool, REFUSED_BUDGET, "exceed allowed tool call requests")
    return None


class PolicyTool(BaseTool):
    """Wraps one of dr_agent's MCP search or browse tools.

    Per call it checks the query's policy and budget (unless a GatedChain around it already
    did), drops blocked results, registers every returned snippet so citations can be
    resolved later, and logs a trace event.

    The wrapper parses the call with its own parser and hands the inner tool a native-mode
    dict. That keeps it working inside a ChainedTool, which swaps a null parser onto copies of
    its tools but would leave the inner tool's parser untouched.
    """

    def __init__(self, inner: BaseTool, kind: str, gated: bool = False):
        assert kind in ("search", "browse")
        super().__init__(tool_parser=inner.tool_parser, timeout=inner.timeout, name=inner.name)
        self.inner = inner
        self.kind = kind
        self.gated = gated

    # Upstream sets this on the browse tool before each query; keep it on the real tool.
    @property
    def bm25_query(self) -> Optional[str]:
        return getattr(self.inner, "bm25_query", None)

    @bm25_query.setter
    def bm25_query(self, value: Optional[str]) -> None:
        self.inner.bm25_query = value

    def _create_error_output(self, error_msg: str, call_id: str, runtime: float, output: str = "", raw_output=None):
        # The client builds this when the agent exceeds max_tool_calls. Upstream's MCP tools
        # return a DocumentToolOutput here, and AutoReasonSearchWorkflow reads .documents.
        return DocumentToolOutput(
            tool_name=self.name, output=output, called=True, error=error_msg,
            runtime=runtime, call_id=call_id, raw_output=raw_output, documents=[],
        )

    async def __call__(self, tool_input: Union[str, Dict[str, Any]]) -> ToolOutput:
        call = _parse(self, tool_input)
        if call is None or not call.content.strip():
            return _refusal(self, "No valid query found in tool call.", "no query")
        query = call.content.strip()
        native = {"url": query} if self.kind == "browse" else {"query": query, **call.parameters}

        state = context.current()
        if state is None:  # used outside the runner, e.g. in an interactive session
            return await self.inner(native)
        if not self.gated and (refused := admit(self, self.kind, call)):
            return refused

        start = time.time()
        try:
            output = await self.inner(native)
        except Exception as e:
            # dr_agent's MCP client retries transient failures (3 tries, backoff) and then
            # raises; hand the failure to the agent instead of ending the query.
            output = DocumentToolOutput(
                tool_name=self.name, output="", called=True, error=f"Query failed: {e}",
                call_id=self._generate_call_id(), documents=[],
            )
        removed = 0
        if getattr(output, "documents", None):
            def label(d):
                # crawl4ai returns no page title, so for pages also look at the opening text.
                return f"{d.title or ''} {(d.text or '')[:300]}" if self.kind == "browse" else d.title

            kept = [d for d in output.documents if not state.policy.is_blocked(d.url, label(d))]
            removed = len(output.documents) - len(kept)
            if removed:
                output.documents = kept
                # The inner tool built its text from every result, blocked ones included.
                output.output = "\n\n".join(d.stringify() for d in kept)
                if not kept and not output.error:
                    # A fetched page can turn out to be blocked (e.g. a link that redirects
                    # to a blocked article, caught by its title).
                    output.error = BLOCKED_PAGE if self.kind == "browse" else "No results found for the query."
        _register(state, output)
        docs = getattr(output, "documents", None) or []
        state.tracer.log(
            "tool_call",
            latency_s=round(time.time() - start, 3),
            n_docs=len(docs),
            # Browse tools report a failed fetch on the page itself, not as a tool error.
            doc_errors=sum(1 for d in docs if d.error) or None,
            removed_by_policy=removed,
            error=output.error or None,
            budget_used=state.budget().used,
            tool=self.name, query=query[:500], params=call.parameters,
        )
        return output

    def _format_output(self, output: ToolOutput) -> str:
        if output.error and not getattr(output, "documents", None):
            return output.output or output.error
        return self.inner._format_output(output)

    def _generate_tool_schema(self) -> Dict[str, Any]:
        return self.inner._generate_tool_schema()


class GatedChain(ChainedTool):
    """The browse chain (fetch the page, then the page reader) with policy and budget checked
    before it runs.

    Inside the chain a refusal would be lost: ChainedTool turns any step's error into an
    output with called=False, which the client never shows, so the model would go on to
    invent the page. Checking here returns the refusal as text the model sees. It stays a
    ChainedTool so DR Tulu's workflow code treats it exactly like upstream's chain.
    """

    async def __call__(self, tool_input: Union[str, Dict[str, Any]]) -> ToolOutput:
        call = _parse(self, tool_input)
        if call is not None and call.content.strip() and (refused := admit(self, "browse", call)):
            return refused
        output = await super().__call__(tool_input)
        state = context.current()
        if state is not None and not output.called:
            raw = output.raw_output if isinstance(output.raw_output, dict) else {}
            steps = raw.get("outputs") or []
            if raw.get("failed_at") == 0 and steps and steps[0].error == BLOCKED_PAGE:
                # The fetched page was blocked after the fact; say so, as for a blocked URL.
                return _refusal(self, BLOCKED_PAGE, "blocked page")
            # Otherwise a step failed, typically the page reader timing out (60 s in
            # upstream's AgentAsTool). Upstream shows the agent nothing; record it here.
            state.tracer.log("chain_failed", tool=self.name, query=(call.content[:500] if call else ""), error=output.error)
        return output


def label_pages(outputs: List[ToolOutput]) -> str:
    """ChainedTool output formatting for the harness: the reader's cleaned page, labelled
    with the fetched page's id so specialists can cite it. The registry entry for that id
    gets the cleaned text, which is what the agent saw."""
    page, cleaned = outputs[0], outputs[-1].output
    docs = getattr(page, "documents", None) or []
    if not docs:
        return cleaned
    source_id = f"{page.call_id}-0"
    state = context.current()
    if state is not None and (entry := state.sources.get(source_id)):
        entry["text"] = cleaned[:1500]
    return f"<webpage id={source_id}>\nTitle: {docs[0].title}\nURL: {docs[0].url}\n{cleaned}\n</webpage>"


class UnavailableTool(BaseTool):
    """Answers calls to a tool the agent's role may not use, so the agent can recover.

    Without it, dr_agent's client finds no matching tool, treats the turn as final and stops.
    Refusals cost no budget and are logged.
    """

    def __init__(self, name: str, allowed: List[str]):
        super().__init__(tool_parser=TOOL_PARSER, name=name)
        self.allowed = allowed

    async def __call__(self, tool_input: Union[str, Dict[str, Any]]) -> ToolOutput:
        state = context.current()
        if state is not None:
            call = _parse(self, tool_input)
            state.tracer.log(
                "tool_call", tool=self.name, refused="not_allowed",
                query=(call.content[:500] if call else ""),
            )
        return ToolOutput(
            tool_name=self.name,
            output=f"The {self.name} tool is not available to you. "
            f"Use only: {', '.join(self.allowed)}.",
            called=True,
            error="not allowed",
            call_id=self._generate_call_id(),
        )

    def _format_output(self, output: ToolOutput) -> str:
        return output.output

    def _generate_tool_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


class ArxivSearchTool(BaseTool):
    """Paper search over the arXiv API, limited to papers submitted before the query's cutoff.

    DeepScholar-Bench restricts every system to arXiv search with this cutoff, and its
    retrieval metrics only count arXiv links, so on that benchmark both of DR Tulu's search
    tool names are served by this tool.
    """

    API = "https://export.arxiv.org/api/query"
    MIN_INTERVAL_S = 3.0  # arXiv asks for at most one request every three seconds
    _lock: Optional[asyncio.Lock] = None
    _last_request = 0.0
    _cache: Optional[Cache] = None

    def __init__(self, name: str, number_documents_to_search: int = 10, timeout: int = 60):
        super().__init__(tool_parser=TOOL_PARSER, timeout=timeout, name=name)
        self.number_documents_to_search = number_documents_to_search

    @classmethod
    def cache(cls) -> Cache:
        if cls._cache is None:
            cls._cache = Cache(str(cache_dir() / "arxiv"))
        return cls._cache

    async def __call__(self, tool_input: Union[str, Dict[str, Any]]) -> DocumentToolOutput:
        call_id = self._generate_call_id()
        start = time.time()
        call = _parse(self, tool_input)
        if call is None or not call.content.strip():
            return self._error("No valid query found in tool call.", call_id, start)
        state = context.current()
        cutoff = state.policy.date_cutoff if state else None
        try:
            limit = int(call.parameters.get("limit", self.number_documents_to_search))
        except (TypeError, ValueError):
            limit = self.number_documents_to_search
        limit = max(1, min(limit, 20))
        try:
            entries = await self._search(call.content.strip(), cutoff, limit)
        except Exception as e:  # network errors become a tool error the agent can read
            return self._error(f"Query failed: {e}", call_id, start)
        if not entries:
            return self._error("No results found for the query.", call_id, start)
        documents = [
            Document(
                title=e["title"],
                url=e["url"],
                snippet=f"{e['published'][:10]} · {e['authors']}\n{e['summary']}",
            )
            for e in entries
        ]
        return DocumentToolOutput(
            tool_name=self.name,
            output="\n\n".join(d.stringify() for d in documents),
            called=True,
            error="",
            runtime=time.time() - start,
            call_id=call_id,
            documents=documents,
            query=call.content.strip(),
            input_params=call.parameters or None,
        )

    def _error(self, message: str, call_id: str, start: float) -> DocumentToolOutput:
        return DocumentToolOutput(
            tool_name=self.name, output="", called=True, error=message,
            runtime=time.time() - start, call_id=call_id, documents=[],
        )

    async def _search(self, query: str, cutoff: Optional[str], limit: int) -> List[Dict[str, str]]:
        key = ("arxiv-v1", query, cutoff, limit)
        cached = self.cache().get(key)
        if cached is not None:
            return cached
        cls = type(self)
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        async with cls._lock:
            await asyncio.to_thread(self._wait_turn)
            # Ask for extra results: the cutoff is enforced again on `published` below.
            text = await asyncio.to_thread(self._request, query, cutoff, limit * 3)
        entries = parse_arxiv_feed(text)
        if cutoff:
            entries = [e for e in entries if e["published"][:10] < cutoff]
        entries = entries[:limit]
        self.cache().set(key, entries)
        return entries

    def _wait_turn(self) -> None:
        """Space requests MIN_INTERVAL_S apart across every process sharing the cache dir.

        The asyncio lock only covers one process; parallel runs in a job, or several jobs,
        would otherwise each hit arXiv every few seconds and draw 429s. The last request
        time lives in a lock file (fcntl locks also hold across nodes on Bouchet's GPFS).
        """
        try:
            import fcntl
        except ImportError:  # Windows: fall back to the per-process spacing
            fcntl = None
        cls = type(self)
        if fcntl is None:
            wait = cls.MIN_INTERVAL_S - (time.time() - cls._last_request)
            if wait > 0:
                time.sleep(wait)
            cls._last_request = time.time()
            return
        with open(cache_dir() / "arxiv.lock", "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                last = float(f.read().strip() or 0)
                wait = cls.MIN_INTERVAL_S - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
                f.seek(0)
                f.truncate()
                f.write(str(time.time()))
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _request(self, query: str, cutoff: Optional[str], max_results: int) -> str:
        # Same query shape as LOTUS's arXiv search, which DeepScholar-Bench's reference
        # pipeline uses: "(query) AND (submittedDate:[start TO end])".
        terms = " ".join(query.replace('"', " ").replace("(", " ").replace(")", " ").split())
        search = f"({terms})"
        if cutoff:
            search += f" AND (submittedDate:[190001010000 TO {cutoff.replace('-', '')}0000])"
        params = {"search_query": search, "max_results": max_results, "sortBy": "relevance"}
        # arXiv answers bursts with 429/503 and is sometimes just slow; back off while holding
        # the lock so every concurrent query waits instead of piling on.
        for delay in (10, 30, 60, None):
            try:
                response = requests.get(self.API, params=params, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError):
                if delay is None:
                    raise
                time.sleep(delay)
                continue
            if response.status_code not in (429, 500, 502, 503) or delay is None:
                break
            time.sleep(delay)
        response.raise_for_status()
        return response.text

    def _format_output(self, output: ToolOutput) -> str:
        if output.error:
            return output.error
        return "\n".join(
            f"<snippet id={output.call_id}-{i}>\n{doc.stringify()}\n</snippet>"
            for i, doc in enumerate(output.documents)
        )

    def _generate_tool_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        }


class OpenAlexSearchTool(BaseTool):
    """Paper search over OpenAlex (titles and abstracts, every field), a keyless stand-in for
    Semantic Scholar's snippet search while we have no S2 key.

    OpenAlex meters searches: about 100 a day with no key and 1,000 with a free key
    (OPENALEX_API_KEY). Every result is cached, and a 429 (daily budget spent) reaches the
    agent as a tool error and is not cached. It returns abstracts, where S2 returns passages
    from inside papers, so expect thinner evidence than the paper's setup.
    """

    API = "https://api.openalex.org/works"
    _cache: Optional[Cache] = None

    def __init__(self, name: str, number_documents_to_search: int = 10, timeout: int = 60):
        super().__init__(tool_parser=TOOL_PARSER, timeout=timeout, name=name)
        self.number_documents_to_search = number_documents_to_search

    @classmethod
    def cache(cls) -> Cache:
        if cls._cache is None:
            cls._cache = Cache(str(cache_dir() / "openalex"))
        return cls._cache

    async def __call__(self, tool_input: Union[str, Dict[str, Any]]) -> DocumentToolOutput:
        call_id, start = self._generate_call_id(), time.time()
        call = _parse(self, tool_input)
        if call is None or not call.content.strip():
            return self._error("No valid query found in tool call.", call_id, start)
        query, params = clean_openalex_query(call.content, call.parameters)
        if not query:
            return self._error("No valid query found in tool call.", call_id, start)
        try:
            limit = max(1, min(int(params.get("limit", self.number_documents_to_search)), 25))
        except (TypeError, ValueError):
            limit = self.number_documents_to_search
        years = openalex_year_filter(params.get("year"))
        try:
            works = await self._search("openalex-v2", query, limit, years)
            # OpenAlex needs every term to match, so the long keyword queries DR Tulu learned
            # on S2 often find nothing; retry once as an OR, which ranks by terms matched
            if not works and (any_terms := openalex_any_terms(query)):
                works = await self._search("openalex-or-v1", any_terms, limit, years)
        except Exception as e:
            return self._error(f"Query failed: {e}", call_id, start)
        documents = [Document(title=w["title"], url=w["url"], snippet=w["snippet"]) for w in works]
        if not documents:
            return self._error("No results found for the query.", call_id, start)
        return DocumentToolOutput(
            tool_name=self.name, output="\n\n".join(d.stringify() for d in documents), called=True,
            error="", runtime=time.time() - start, call_id=call_id, documents=documents, query=query,
        )

    def _error(self, message: str, call_id: str, start: float) -> DocumentToolOutput:
        return DocumentToolOutput(
            tool_name=self.name, output="", called=True, error=message,
            runtime=time.time() - start, call_id=call_id, documents=[],
        )

    async def _search(self, version: str, query: str, limit: int, years: Optional[str]) -> List[Dict[str, str]]:
        key = (version, query, limit, years)
        works = self.cache().get(key)
        if works is None:
            works = await asyncio.to_thread(self._request, query, limit, years)
            self.cache().set(key, works)
        return works

    def _request(self, query: str, limit: int, years: Optional[str] = None) -> List[Dict[str, str]]:
        params = {
            "search": query, "per-page": limit,
            "select": "id,doi,display_name,publication_year,abstract_inverted_index,primary_location",
        }
        if years:
            params["filter"] = f"publication_year:{years}"
        if key := os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = key
        for delay in (2, 5, None):
            response = requests.get(self.API, params=params, timeout=self.timeout)
            if response.status_code == 429 and "budget" in response.text.lower():
                break  # the daily budget is spent: retrying today will not help
            if response.status_code not in (429, 500, 502, 503) or delay is None:
                break
            time.sleep(delay)
        response.raise_for_status()
        return [parse_openalex_work(w) for w in response.json().get("results", [])]

    def _format_output(self, output: ToolOutput) -> str:
        if output.error:
            return output.error
        return "\n".join(
            f"<snippet id={output.call_id}-{i}>\n{doc.stringify()}\n</snippet>"
            for i, doc in enumerate(output.documents)
        )

    def _generate_tool_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}


_INLINE_PARAM = re.compile(r"\b(limit|year|fieldsOfStudy)\s*=\s*(\S+)", re.IGNORECASE)


def clean_openalex_query(text: str, parameters: Dict[str, Any]) -> tuple:
    """Make a model's query fit OpenAlex: drop double quotes (OpenAlex treats a quoted string
    as an exact phrase, which S2 does not, so quoted queries came back empty) and move
    parameters the model typed into the query text ("... limit=5") back into the parameters."""
    params = dict(parameters or {})
    for name, value in _INLINE_PARAM.findall(text):
        params.setdefault(name.lower() if name.lower() != "fieldsofstudy" else name, value)
    query = _INLINE_PARAM.sub(" ", text).replace('"', " ").replace("\u201c", " ").replace("\u201d", " ")
    return " ".join(query.split()), params


def openalex_any_terms(query: str) -> Optional[str]:
    """The query as an OR of its terms (lowercased so a stray AND/OR/NOT is a plain word),
    or None when it has a single term and an OR would search the same thing."""
    terms = [t for t in re.split(r"[\s()]+", query.lower()) if t]
    return " OR ".join(dict.fromkeys(terms)) if len(set(terms)) > 1 else None


def openalex_year_filter(year: Any) -> Optional[str]:
    """S2's year parameter ("2024", "2022-2025", "2020-", "-2019") as an OpenAlex
    publication_year filter value, or None when it is missing or unreadable."""
    m = re.fullmatch(r"\s*(\d{4})?\s*(-)?\s*(\d{4})?\s*", str(year or ""))
    if not m or not (m.group(1) or m.group(3)):
        return None
    lo, dash, hi = m.groups()
    if not dash:
        return lo or hi
    if lo and hi:
        return f"{lo}-{hi}"
    return f">{int(lo) - 1}" if lo else f"<{int(hi) + 1}"


def parse_openalex_work(work: Dict[str, Any]) -> Dict[str, str]:
    """Title, a link (DOI, else landing page, else the OpenAlex id) and 'year · venue' plus the
    abstract, rebuilt from OpenAlex's inverted index (word -> positions)."""
    index = work.get("abstract_inverted_index") or {}
    positions = sorted((p, word) for word, ps in index.items() for p in ps)
    abstract = " ".join(word for _, word in positions)
    location = work.get("primary_location") or {}
    venue = ((location.get("source") or {}).get("display_name")) or ""
    url = work.get("doi") or location.get("landing_page_url") or work.get("id") or ""
    meta = " · ".join(str(x) for x in (work.get("publication_year"), venue) if x)
    return {
        "title": " ".join((work.get("display_name") or "").split()),
        "url": url,
        "snippet": (meta + "\n" if meta else "") + (abstract[:1200] or "(no abstract available)"),
    }


_ATOM = "{http://www.w3.org/2005/Atom}"


def parse_arxiv_feed(text: str) -> List[Dict[str, str]]:
    root = ET.fromstring(text)
    entries = []
    for entry in root.iter(f"{_ATOM}entry"):
        url = (entry.findtext(f"{_ATOM}id") or "").strip()
        if "arxiv.org/abs/" not in url:  # the API returns a lone error entry for bad queries
            continue
        authors = [a.findtext(f"{_ATOM}name") or "" for a in entry.findall(f"{_ATOM}author")]
        entries.append(
            {
                "title": " ".join((entry.findtext(f"{_ATOM}title") or "").split()),
                "url": "https://" + normalize_url(url),  # version-free abs link
                "published": (entry.findtext(f"{_ATOM}published") or "").strip(),
                "authors": ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else ""),
                "summary": " ".join((entry.findtext(f"{_ATOM}summary") or "").split())[:1200],
            }
        )
    return entries
