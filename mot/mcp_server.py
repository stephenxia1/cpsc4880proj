"""dr_agent's MCP tool server, patched for long batch runs: python -m mot.mcp_server --port P

Four changes, all applied before dr_agent.mcp_backend.main runs (every flag passes through;
the fourth, crawl4ai caching, is described in cache_crawl4ai):

1. Tools run in a thread pool. FastMCP calls a sync tool function directly on its event
   loop, and every search and browse tool in dr_agent is sync, so upstream's server handles
   one call at a time: a slow page fetch stalls every concurrent query.
2. Cached responses never expire (upstream: 10 days), so reruns, rescoring and ablations
   replay the same search results. Upstream decides caching when it imports the API
   modules, so --no-cache has no effect; delete $MCP_CACHE_DIR to start fresh.
3. Semantic Scholar errors are raised instead of returned. Upstream returns the error body
   (e.g. a 429) as a normal result, which the cache would then keep forever. Calls are also
   spaced S2_MIN_INTERVAL_S apart (default 1.0, the API's per-key limit) with backoff on 429.
"""

import asyncio
import functools
import inspect
import os
import runpy
import threading
import time

from .env import cache_dir

# Must be set before dr_agent.mcp_backend.cache is imported: it builds its cache on import.
os.environ.setdefault("MCP_CACHE_DIR", str(cache_dir() / "mcp"))

import anyio.to_thread  # noqa: E402
from dr_agent.mcp_backend import cache  # noqa: E402
from dr_agent.mcp_backend.apis import semantic_scholar_apis as s2  # noqa: E402
from fastmcp.tools.tool import FunctionTool  # noqa: E402


def run_sync_tools_in_threads() -> None:
    original = FunctionTool.run

    async def run(self, arguments):
        if inspect.iscoroutinefunction(self.fn):
            return await original(self, arguments)
        # FunctionTool.run is async but calls the sync tool inline; give it its own loop in a
        # worker thread instead of the server's.
        return await anyio.to_thread.run_sync(functools.partial(asyncio.run, original(self, arguments)))

    FunctionTool.run = run


def keep_cache_forever() -> None:
    cache.DEFAULT_CACHE.cache_ttl = None  # diskcache: expire=None keeps entries forever


def guard_semantic_scholar() -> None:
    raw = s2.search_semantic_scholar_snippets.__wrapped__  # the function under @cached()
    min_interval = float(os.environ.get("S2_MIN_INTERVAL_S", "1.0"))
    lock = threading.Lock()
    last = [0.0]

    # Same name and signature as upstream, so cache keys (and existing cache entries) match.
    def search_semantic_scholar_snippets(query_params, *, offset=0, limit=10, timeout=s2.TIMEOUT):
        for attempt in range(5):
            with lock:
                wait = min_interval - (time.time() - last[0])
                if wait > 0:
                    time.sleep(wait)
                last[0] = time.time()
            result = raw(query_params, offset=offset, limit=limit, timeout=timeout)
            if isinstance(result, dict) and isinstance(result.get("data"), list):
                return result
            rate_limited = isinstance(result, dict) and (
                str(result.get("code")) == "429" or "Too Many Requests" in str(result.get("message", ""))
            )
            if rate_limited and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Semantic Scholar snippet search failed: {str(result)[:300]}")

    s2.search_semantic_scholar_snippets = cache.cached()(search_semantic_scholar_snippets)


def cache_crawl4ai() -> None:
    """Cache successful crawl4ai fetches like every other tool; upstream caches none of them.

    Every fetch starts its own headless Chromium, so concurrent fetches are also capped at
    CRAWL4AI_MAX_CONCURRENT (default 8).
    """
    from dr_agent.mcp_backend.local import crawl4ai_fetcher as c4

    fetch = c4.fetch_markdown
    store = cache.DEFAULT_CACHE.cache
    limit = int(os.environ.get("CRAWL4AI_MAX_CONCURRENT", "8"))
    slots = []  # created on first use, inside the server's event loop

    async def fetch_markdown(url, query=None, ignore_links=True, use_pruning=False, bypass_cache=True,
                             headless=True, timeout_ms=60000, include_html=False):
        key = ("crawl4ai-v1", url, query, ignore_links, use_pruning, include_html)
        hit = store.get(key)
        if hit is not None:
            return c4.Crawl4AiResult(**hit)
        if not slots:
            slots.append(asyncio.Semaphore(limit))
        async with slots[0]:
            result = await fetch(url=url, query=query, ignore_links=ignore_links, use_pruning=use_pruning,
                                 bypass_cache=bypass_cache, headless=headless, timeout_ms=timeout_ms,
                                 include_html=include_html)
        if result.success:
            store.set(key, result.model_dump())
        return result

    # The MCP tool imports fetch_markdown from the module at call time, so this takes effect.
    c4.fetch_markdown = fetch_markdown


def patch() -> None:
    run_sync_tools_in_threads()
    keep_cache_forever()
    guard_semantic_scholar()
    cache_crawl4ai()


if __name__ == "__main__":
    patch()
    # main.py's `from .apis.semantic_scholar_apis import ...` now picks up the patched function.
    runpy.run_module("dr_agent.mcp_backend.main", run_name="__main__", alter_sys=True)
