"""Audited adapters with bounded retries, shared arXiv pacing, and response replay."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from defusedxml import ElementTree
import httpx
import pandas as pd

from mot.policy import ToolPolicy, arxiv_id, normalize_url
from mot.benchmarks.drb2 import ALWAYS_BLOCKED
from .budget import GuardError
from .shared_arxiv import TRANSIENT_SERVER_ERRORS

ATOM = "{http://www.w3.org/2005/Atom}"
COLUMNS = ["title", "url", "snippet", "date"]
ARXIV_MAX_ATTEMPTS = 3
ARXIV_MAX_BACKOFF = 60.0


_OA_WORK_SELECT = (
    "id,title,doi,publication_date,abstract_inverted_index,"
    "primary_location,locations,cited_by_count,authorships"
)


class _ArxivRetry(Exception):
    def __init__(self, record, delay):
        self.record, self.delay = record, delay


class Retrieval:
    def __init__(self, request, ledger, *, enable_web=False, tavily_key=None, client=None,
                 arxiv_interval=None, clock=time.monotonic, sleep=time.sleep,
                 shared_state_dir=None, search_backend=None):
        self.request, self.ledger, self.enable_web, self.tavily_key = request, ledger, enable_web, tavily_key
        backend = (search_backend or os.environ.get("DS_SEARCH_BACKEND") or "arxiv").strip().lower()
        if backend not in {"arxiv", "openalex"}:
            raise GuardError("Unsupported search backend")
        if request.benchmark == "deepscholar" and backend != "arxiv":
            raise GuardError("DeepScholar-Bench requires arXiv-only search")
        self.search_backend = backend
        self.policy = ToolPolicy.build(
            blocked_urls=[*request.blocked_urls, *ALWAYS_BLOCKED],
            blocked_titles=request.blocked_titles,
            allowed_hosts=["arxiv.org"] if request.benchmark == "deepscholar" else None,
            date_cutoff=request.cutoff,
        )
        if request.benchmark == "deepscholar" and enable_web:
            raise GuardError("DeepScholar-Bench requires arXiv-only search")
        self.client = client or httpx.Client(timeout=30, follow_redirects=False, trust_env=False)
        self.sources = {}
        self.openalex_ids = {}
        self.fulltext = {}
        self.findings = []
        self.audit = []
        self.arxiv_interval = (3.0 if client is None else 0.0) if arxiv_interval is None else arxiv_interval
        self.graph_interval = 3.0 if backend == "arxiv" else (0.0 if client is not None else 0.25)
        self.clock, self.sleep = clock, sleep
        self.last_arxiv_end = None
        self.last_graph_end = None
        self.graph_cache = {}
        self.request_lock = threading.RLock()
        self.shared_arxiv = None
        if client is None or shared_state_dir is not None:
            from .shared_arxiv import SharedArxiv
            directory = shared_state_dir or os.environ.get("DS_RETRIEVAL_STATE") or (
                Path(__file__).resolve().parents[2] / ".cache/arxiv-transport-v1"
            )
            self.shared_arxiv = SharedArxiv(directory)

    def _safe_url(self, url):
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or parts.password or parts.port not in {None, 80, 443}):
            return False
        host = parts.hostname.lower()
        if self.request.benchmark == "deepscholar" and host not in {"arxiv.org", "www.arxiv.org"}:
            return False
        if host in {"localhost", "metadata.google.internal"} or "." not in host:
            return False
        try:
            if not ipaddress.ip_address(host).is_global:
                return False
        except ValueError:
            pass
        return self.policy.may_browse(url)

    def _eligible(self, row):
        url, title = str(row.get("url", "")), str(row.get("title", ""))
        if not self._safe_url(url) or self.policy.is_blocked(url, title):
            return False
        if self.request.cutoff:
            try:
                day = datetime.fromisoformat(str(row.get("date", "")).replace("Z", "+00:00")).date()
                if day >= datetime.strptime(self.request.cutoff, "%Y-%m-%d").date():
                    return False
            except ValueError:
                return False  # Unknown dates are never accepted under a cutoff.
        return True

    def _admit(self, row):
        if not self._eligible(row):
            return False
        url = str(row["url"])
        key = normalize_url(url)
        existing = self.sources.get(key)
        updated = dict(row)
        if existing and len(str(existing.get("snippet", ""))) > len(str(updated.get("snippet", ""))):
            updated["snippet"] = existing["snippet"]
        self.sources[key] = updated
        return True

    @staticmethod
    def _corpus(corpus):
        return str(getattr(corpus, "name", corpus)).upper()

    @staticmethod
    def _retry_after(value):
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                return None

    def _request(self, method, url, *, allow_redirect_response=False,
                 allow_missing=False, allow_rate_limit=False, **kwargs):
        retryable = method == "GET" and urlsplit(url).hostname in {
            "export.arxiv.org", "arxiv.org", "www.arxiv.org"}
        attempts = ARXIV_MAX_ATTEMPTS if retryable else 1
        if retryable:
            kwargs.setdefault("timeout", httpx.Timeout(60.0, connect=10.0))
        recovered = []
        for attempt in range(1, attempts + 1):
            try:
                response = self._request_once(
                    method, url, allow_redirect_response=allow_redirect_response,
                    allow_missing=allow_missing,
                    allow_rate_limit=allow_rate_limit,
                    retry_timeout=retryable and attempt < attempts,
                    retry_arxiv_http=retryable and attempt < attempts,
                    attempt=attempt, **kwargs)
                if response.status_code == 200:
                    for record in recovered:
                        record["recovered"] = True
                return response
            except _ArxivRetry as exc:
                recovered.append(exc.record)
                self.sleep(exc.delay)
            except (httpx.ReadTimeout, httpx.ConnectTimeout):
                with self.request_lock:
                    delay = max(3.0 * 2 ** (attempt - 1), self.arxiv_interval)
                    self.audit.append({"operation": "provider_timeout_backoff",
                                       "provider": "arxiv", "attempt": attempt,
                                       "wait_seconds": delay})
                    self.sleep(delay)

    def _request_once(self, method, url, *, allow_redirect_response=False,
                      allow_missing=False, allow_rate_limit=False, retry_timeout=False, attempt=1,
                      retry_arxiv_http=False, max_response_bytes=None, **kwargs):
        host = urlsplit(url).hostname
        provider = "arxiv" if host in {"export.arxiv.org", "arxiv.org", "www.arxiv.org"} else (
            "openalex" if host == "api.openalex.org" else
            "tavily" if host == "api.tavily.com" else "web_read")
        backoff = 15.0 * 2 ** (attempt - 1) if retry_arxiv_http else ARXIV_MAX_BACKOFF
        with self.request_lock:
            self.ledger._check()
            if provider == "arxiv" and self.last_arxiv_end is not None:
                wait = self.arxiv_interval - (self.clock() - self.last_arxiv_end)
                if wait > 0:
                    self.sleep(wait)
            started = self.clock()
            record = {"operation": "http", "provider": provider, "method": method,
                      "started_at": datetime.now(timezone.utc).isoformat(),
                      "attempt": attempt}
            def dispatch():
                nonlocal started
                self.ledger.retrieval("tavily_search" if provider == "tavily" else "http_get")
                started = self.clock()
                record["started_at"] = datetime.now(timezone.utc).isoformat()
                if max_response_bytes is None:
                    return self.client.request(method, url, **kwargs)
                else:
                    with self.client.stream(method, url, **kwargs) as streamed:
                        content = bytearray()
                        for chunk in streamed.iter_bytes():
                            content.extend(chunk)
                            if len(content) > max_response_bytes:
                                raise GuardError("Response exceeded download limit")
                        return httpx.Response(
                            streamed.status_code, headers={
                                k: v for k, v in streamed.headers.items()
                                if k.lower() not in {"content-encoding", "content-length"}
                            },
                            content=bytes(content), request=streamed.request,
                        )
            try:
                if provider == "arxiv" and method == "GET" and self.shared_arxiv is not None:
                    from .shared_arxiv import CooldownActive
                    try:
                        response, cache = self.shared_arxiv.request(
                            url, kwargs.get("params"), dispatch, rate_limit_floor=backoff)
                    except CooldownActive as exc:
                        self.ledger.provider_failure({
                            "provider": "arxiv", "status": 429, "local_cooldown": True,
                            "retry_after_seconds": exc.seconds,
                        })
                    if max_response_bytes is not None and len(response.content) > max_response_bytes:
                        raise GuardError("Response exceeded download limit")
                    if cache["cache_hit"]:
                        event = {"operation": "response_cache_hit", "provider": "arxiv", **cache}
                        self.audit.append(event)
                        with self.ledger.lock:
                            self.ledger.events.append({"kind": "retrieval_cache_hit", **event})
                            self.ledger._record("retrieval_cache_hit")
                        return response
                    record.update(cache)
                else:
                    response = dispatch()
            except httpx.RequestError as exc:
                record.update(error_type=type(exc).__name__, elapsed_seconds=round(self.clock()-started, 3))
                will_retry = retry_timeout and isinstance(exc, (httpx.ReadTimeout, httpx.ConnectTimeout))
                record["will_retry"] = will_retry
                self.audit.append(record)
                if will_retry:
                    with self.ledger.lock:
                        self.ledger.events.append({"kind": "provider_timeout_retry", **record})
                        self.ledger._record("provider_timeout_retry")
                    raise
                self.ledger.provider_failure(record)
            finally:
                if provider == "arxiv":
                    self.last_arxiv_end = self.clock()
            record.update(status=response.status_code, elapsed_seconds=round(self.clock()-started, 3),
                          retry_after_seconds=self._retry_after(response.headers.get("retry-after")))
            self.audit.append(record)
            if retry_arxiv_http and (
                response.status_code in TRANSIENT_SERVER_ERRORS
                or (response.status_code == 429 and not allow_rate_limit)
            ):
                delay = max(backoff, record["retry_after_seconds"] or 0.0)
                if delay <= ARXIV_MAX_BACKOFF:
                    record.update(will_retry=True, backoff_seconds=delay)
                    raise _ArxivRetry(record, delay)
            if (response.status_code in {401, 403} or response.status_code >= 500
                    or (response.status_code == 429 and not allow_rate_limit)):
                self.ledger.provider_failure(record)
            if not (allow_redirect_response and response.is_redirect) and not (
                    allow_missing and response.status_code == 404) and not (
                    allow_rate_limit and response.status_code == 429):
                response.raise_for_status()
            return response

    def _get(self, url, *, allow_redirect_response=False, allow_missing=False,
             allow_rate_limit=False, **kwargs):
        return self._request(
            "GET", url, allow_redirect_response=allow_redirect_response,
            allow_missing=allow_missing, allow_rate_limit=allow_rate_limit, **kwargs)

    def search(self, corpus, query, K=10, **kwargs):
        corpus = self._corpus(corpus)
        if type(K) is not int or K <= 0 or K > 100:
            raise GuardError("Invalid search result count")
        if hasattr(self.ledger, "acquire_query"):
            if corpus != "ARXIV" or K > 50:
                raise GuardError("Matched comparison requires arXiv and at most 50 results")
            self.ledger.acquire_query()
        if corpus == "ARXIV" and self.search_backend == "openalex":
            flt = ["has_abstract:true"]
            if self.request.cutoff:
                flt.append(f"to_publication_date:{self.request.cutoff}")
            payload = self._graph_get("works", {
                "search": query, "filter": ",".join(flt),
                "per_page": K, "select": _OA_WORK_SELECT,
            })
            results = payload.get("results", []) if isinstance(payload, dict) else []
            rows = [r for r in (self._openalex_row(p) for p in results) if r is not None]
        elif corpus == "ARXIV":
            params = {"search_query": query, "start": 0, "max_results": K}
            # Bound retrieval on the provider side too; the local admission check
            # below remains authoritative and uses the request's strict cutoff.
            if self.request.cutoff:
                day = self.request.cutoff.replace("-", "")
                # arXiv dates back to 1991; its search API rejects year 0000.
                params["search_query"] = f"({query}) AND submittedDate:[199101010000 TO {day}0000]"
            response = self._get("https://export.arxiv.org/api/query", params=params)
            tree = ElementTree.fromstring(response.content)
            rows = [{
                "url": entry.findtext(ATOM + "id", ""),
                "title": " ".join(entry.findtext(ATOM + "title", "").split()),
                "snippet": " ".join(entry.findtext(ATOM + "summary", "").split()),
                "date": entry.findtext(ATOM + "published", ""),
                "authors": [" ".join(a.findtext(ATOM + "name", "").split())
                            for a in entry.findall(ATOM + "author")
                            if a.findtext(ATOM + "name", "").strip()],
            } for entry in tree.findall(ATOM + "entry")]
        elif corpus == "TAVILY" and self.enable_web and self.tavily_key:
            response = self._request("POST", "https://api.tavily.com/search", json={
                "api_key": self.tavily_key, "query": query, "max_results": min(K, 20),
                "include_raw_content": False,
            })
            rows = [{
                "url": row.get("url", ""), "title": row.get("title", ""),
                "snippet": row.get("content", ""), "date": row.get("published_date", ""),
            } for row in response.json().get("results", [])]
        else:
            raise GuardError("Corpus disabled or missing explicit search credentials")
        accepted = []
        for row in rows[:K]:
            oid = row.pop("_openalex_id", "")
            if corpus == "ARXIV" and self.search_backend == "arxiv":
                if urlsplit(row["url"]).hostname not in {"arxiv.org", "www.arxiv.org"}:
                    continue
            admitted = self._admit_row_with_oid(row, oid)
            if admitted is not None:
                accepted.append(admitted)
        # Do not log rejected text, query contents, titles, or provider keys.
        provider = "openalex" if (corpus == "ARXIV" and self.search_backend == "openalex") else corpus
        self.audit.append({"operation": "search", "corpus": corpus, "provider": provider,
                           "returned": len(rows), "accepted": len(accepted)})
        frame = pd.DataFrame(accepted, columns=COLUMNS)
        if corpus == "ARXIV":
            return frame.rename(columns={"url": "link", "snippet": "abstract", "date": "published"})
        return frame.rename(columns={"snippet": "content"})

    def extract(self, corpus, doc_id):
        corpus = self._corpus(corpus)
        if corpus == "ARXIV":
            aid = arxiv_id(doc_id) or arxiv_id("https://arxiv.org/abs/" + doc_id)
            matches = [row for row in self.sources.values() if arxiv_id(row["url"]) == aid and aid]
            if not matches and self.search_backend == "openalex":
                key = normalize_url(doc_id)
                if key in self.sources:
                    matches = [self.sources[key]]
            if not matches:
                raise GuardError("Read requires an already admitted source")
            self.ledger.retrieval("admitted_abstract_read")
            row = matches[0]
            return pd.DataFrame([dict(url=row["url"], full_text=row["snippet"])])
        if corpus != "TAVILY" or not self.enable_web:
            raise GuardError("Read corpus disabled")
        if self.request.cutoff:
            raise GuardError("Date-limited web reads require verified final-page dates; currently disabled")
        if normalize_url(doc_id) not in self.sources or not self._safe_url(doc_id):
            raise GuardError("Read requires an already admitted source")
        url = doc_id
        for _ in range(4):
            if not self._safe_url(url):
                raise GuardError("Blocked redirect target")
            response = self._get(url, allow_redirect_response=True)
            if response.is_redirect:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            if "html" not in response.headers.get("content-type", "").lower():
                raise GuardError("Only HTML webpage reads are supported")
            soup = BeautifulSoup(response.text, "html.parser")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            if self.policy.is_blocked(url, title):
                raise GuardError("Blocked final source/title")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            text = soup.get_text(" ", strip=True)[:100_000]
            self.audit.append({"operation": "read", "redirect_checked": True})
            return pd.DataFrame([dict(url=doc_id, full_text=text)])
        raise GuardError("Redirect limit reached")

    def _graph_get(self, path, params=None):
        """Cache OpenAlex responses and pace at most three rate-limited attempts."""
        cache_key = (path, tuple(sorted((params or {}).items())))
        query_params = dict(params or {})
        if key := os.environ.get("OPENALEX_API_KEY"):
            query_params["api_key"] = key
        with self.request_lock:
            self.ledger._check()
            if cache_key in self.graph_cache:
                self.audit.append({"operation": "graph_cache_hit", "provider": "openalex"})
                return self.graph_cache[cache_key]
            for attempt in range(3):
                if self.last_graph_end is not None and self.graph_interval > 0:
                    wait = self.graph_interval - (self.clock() - self.last_graph_end)
                    if wait > 0:
                        self.sleep(wait)
                try:
                    response = self._get(
                        f"https://api.openalex.org/{path}", params=query_params,
                        allow_missing=True, allow_rate_limit=True,
                    )
                finally:
                    self.last_graph_end = self.clock()
                if response.status_code != 429:
                    payload = None if response.status_code == 404 else response.json()
                    if payload is not None and not isinstance(payload, dict):
                        raise GuardError("Invalid OpenAlex response")
                    self.graph_cache[cache_key] = payload
                    return payload
                delay = self._retry_after(response.headers.get("retry-after"))
                if attempt == 2 or (delay is not None and delay > 60):
                    self.ledger.provider_failure({
                        "provider": "openalex", "status": 429, "attempts": attempt + 1,
                        "retry_after_seconds": delay,
                    })
                self.sleep(max(3.0, delay if delay is not None else 10 * 2 ** attempt))

    @staticmethod
    def _openalex_arxiv_id(paper):
        """Find a valid arXiv identifier in a work's DOI or repository locations."""
        urls = [paper.get("doi")]
        for location in paper.get("locations") or []:
            if isinstance(location, dict):
                urls.extend([location.get("landing_page_url"), location.get("pdf_url")])
        for url in urls:
            if not isinstance(url, str):
                continue
            parts = urlsplit(url)
            if parts.hostname in {"arxiv.org", "www.arxiv.org"}:
                aid = arxiv_id(url)
            elif parts.hostname == "doi.org" and parts.path.lower().startswith("/10.48550/arxiv."):
                raw = parts.path[len("/10.48550/arxiv."):]
                aid = arxiv_id("https://arxiv.org/abs/" + raw)
            else:
                continue
            if aid:
                return aid
        return None

    @staticmethod
    def _reconstruct_abstract(inv_index):
        """Reconstruct a whitespace-joined abstract from OpenAlex inverted index."""
        if not isinstance(inv_index, dict) or not inv_index:
            return ""
        positions = []
        for word, locs in inv_index.items():
            if not isinstance(word, str) or not isinstance(locs, list):
                continue
            for pos in locs:
                if type(pos) is int and pos >= 0:
                    positions.append((pos, word))
        if not positions:
            return ""
        positions.sort(key=lambda item: item[0])
        return " ".join(word for _, word in positions)

    @classmethod
    def _openalex_row(cls, paper):
        """Convert an OpenAlex work payload into an adapter source row."""
        if not isinstance(paper, dict):
            return None
        title = " ".join(str(paper.get("title") or "").split())
        snippet = " ".join(cls._reconstruct_abstract(paper.get("abstract_inverted_index")).split())
        primary = paper.get("primary_location") or {}
        candidates = [
            paper.get("doi"),
            primary.get("landing_page_url") if isinstance(primary, dict) else None,
            paper.get("id"),
        ]
        url = ""
        for cand in candidates:
            if isinstance(cand, str) and cand.strip().startswith(("http://", "https://")):
                url = cand.strip()
                break
        if not url or not title or not snippet:
            return None
        authors = []
        for auth in paper.get("authorships") or []:
            if isinstance(auth, dict):
                name = ((auth.get("author") or {}).get("display_name") or "").strip()
                if name:
                    authors.append(name)
        return {
            "url": url,
            "title": title,
            "snippet": snippet,
            "date": str(paper.get("publication_date") or ""),
            "authors": authors,
            "_openalex_id": str(paper.get("id") or ""),
        }

    def _admit_row_with_oid(self, row, oid=""):
        if not self._admit(row):
            return None
        key = normalize_url(row["url"])
        if oid and re.fullmatch(r"https://openalex.org/W\d+", oid):
            self.openalex_ids[key] = oid
        return self.sources[key]

    def _admit_openalex_rows(self, candidate_rows, *, select=None):
        """Deduplicate, optionally run select callback, and admit OpenAlex neighbor rows."""
        accepted, candidates = [], {}
        existing_keys = set(self.sources) if select else set()
        for raw_row in candidate_rows:
            row = dict(raw_row)
            oid = row.pop("_openalex_id", "")
            key = normalize_url(row.get("url", ""))
            if not key or not self._eligible(row):
                continue
            if select is not None:
                if key not in existing_keys and key not in candidates:
                    candidates[key] = (row, oid)
            elif key not in {normalize_url(r["url"]) for r in accepted}:
                admitted = self._admit_row_with_oid(row, oid)
                if admitted is not None:
                    accepted.append(admitted)
        if select is not None and candidates:
            pairs = list(candidates.values())
            rows = [p[0] for p in pairs]
            chosen = tuple(select(rows))
            if len(set(chosen)) != len(chosen) or any(type(i) is not int or not 0 <= i < len(rows) for i in chosen):
                raise GuardError("Invalid citation-hop candidate selection")
            for i in chosen:
                row, oid = pairs[i]
                admitted = self._admit_row_with_oid(row, oid)
                if admitted is not None:
                    accepted.append(admitted)
        return accepted, candidates

    def _citation_hop_openalex(self, key, K, direction, *, select=None, sort_by_citations=False):
        """OpenAlex-native citation hop for general-literature ResearchQA sources."""
        oid = self.openalex_ids.get(key)
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        if not oid or not re.fullmatch(r"https://openalex.org/W\d+", oid):
            self.audit.append({"operation": "citation_hop", "seed_url": key,
                               "provider": "openalex", "direction": direction,
                               "edges": [], "accepted": 0, "seed_missing": True,
                               **({"eligible_new": 0} if select is not None else {})})
            return pd.DataFrame([], columns=COLUMNS).rename(
                columns={"url": "link", "snippet": "abstract", "date": "published"})
        seed = self._graph_get("works/" + oid.rsplit("/", 1)[-1])
        if seed is not None and not re.fullmatch(r"https://openalex.org/W\d+", str(seed.get("id", ""))):
            raise GuardError("Invalid OpenAlex seed identifier")
        directions = ("references", "citations") if direction == "both" else (direction,)
        candidate_rows, edges, seen_oids = [], [], {oid}
        missing = seed is None
        cutoff_suffix = f",to_publication_date:{self.request.cutoff}" if self.request.cutoff else ""
        for index, edge_direction in enumerate(directions):
            if missing:
                break
            limit = K // len(directions) + (index < K % len(directions))
            if not limit:
                continue
            if edge_direction == "references":
                references = seed.get("referenced_works", [])
                if not isinstance(references, list):
                    raise GuardError("Invalid OpenAlex references")
                ref_limit = max(limit, 50) if sort_by_citations else limit
                references = [r for r in references if isinstance(r, str)
                              and re.fullmatch(r"https://openalex.org/W\d+", r)][:ref_limit]
                if not references:
                    continue
                work_filter = "openalex_id:" + "|".join(references) + ",has_abstract:true" + cutoff_suffix
            else:
                work_filter = "cites:" + seed["id"] + ",has_abstract:true" + cutoff_suffix
            params = {"filter": work_filter, "per_page": limit, "select": _OA_WORK_SELECT}
            if sort_by_citations:
                params["sort"] = "cited_by_count:desc"
            payload = self._graph_get("works", params)
            if payload is None or not isinstance(payload.get("results"), list):
                raise GuardError("Invalid citation graph response")
            for paper in payload["results"][:limit]:
                row = self._openalex_row(paper)
                if not row:
                    continue
                n_oid = row.get("_openalex_id", "")
                if n_oid in seen_oids or not self._safe_url(row["url"]) or self.policy.is_blocked(row["url"], row["title"]):
                    continue
                seen_oids.add(n_oid)
                candidate_rows.append(row)
                edges.append({"openalex_id": n_oid, "direction": edge_direction})
        accepted, candidates = self._admit_openalex_rows(candidate_rows, select=select)
        self.audit.append({"operation": "citation_hop", "seed_url": key,
                           "provider": "openalex", "direction": direction,
                           "edges": edges, "accepted": len(accepted), "seed_missing": missing,
                           **({"eligible_new": len(candidates)} if select is not None else {})})
        return pd.DataFrame(accepted, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def _cocitation_hop_openalex(self, seed_urls, K, *, select=None):
        """OpenAlex-native specificity-ranked co-citation hop across multiple seeds."""
        seed_oids = []
        for seed_url in seed_urls:
            key = normalize_url(seed_url)
            if key not in self.sources or not self._safe_url(seed_url):
                raise GuardError("Citation hop requires an already admitted source")
            oid = self.openalex_ids.get(key)
            if oid and re.fullmatch(r"https://openalex.org/W\d+", oid) and oid not in seed_oids:
                seed_oids.append(oid)
                if len(seed_oids) >= 10:
                    break
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        if not seed_oids:
            self.audit.append({"operation": "cocitation_hop", "provider": "openalex",
                               "seed_count": 0, "candidates": 0, "returned": 0,
                               **({"eligible_new": 0} if select is not None else {})})
            return pd.DataFrame([], columns=COLUMNS).rename(
                columns={"url": "link", "snippet": "abstract", "date": "published"})
        seed_payload = self._graph_get("works", {
            "filter": "openalex_id:" + "|".join(seed_oids),
            "per_page": len(seed_oids),
            "select": "id,referenced_works",
        })
        if seed_payload is None or not isinstance(seed_payload.get("results"), list):
            raise GuardError("Invalid citation graph response")
        co_counts = {}
        for work in seed_payload["results"]:
            if not isinstance(work, dict):
                continue
            refs = work.get("referenced_works") or []
            if not isinstance(refs, list):
                raise GuardError("Invalid OpenAlex references")
            for ref in {r for r in refs if isinstance(r, str) and re.fullmatch(r"https://openalex.org/W\d+", r)}:
                co_counts[ref] = co_counts.get(ref, 0) + 1
        seed_oid_set = set(seed_oids)
        top_refs = [r for r, _ in sorted(co_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                    if r not in seed_oid_set][:50]
        existing_keys = set(self.sources) if select else set()
        scored_rows = []
        if top_refs:
            cutoff_suffix = f",to_publication_date:{self.request.cutoff}" if self.request.cutoff else ""
            meta_payload = self._graph_get("works", {
                "filter": "openalex_id:" + "|".join(top_refs) + ",has_abstract:true" + cutoff_suffix,
                "per_page": len(top_refs),
                "select": _OA_WORK_SELECT,
            })
            if meta_payload is None or not isinstance(meta_payload.get("results"), list):
                raise GuardError("Invalid citation graph response")
            for paper in meta_payload["results"]:
                row = self._openalex_row(paper)
                if not row:
                    continue
                n_oid = row.get("_openalex_id", "")
                n_key = normalize_url(row["url"])
                if (n_oid in seed_oid_set or (select is not None and n_key in existing_keys)
                        or not self._safe_url(row["url"]) or self.policy.is_blocked(row["url"], row["title"])):
                    continue
                local = co_counts.get(n_oid, 1)
                cites = max(0, int(paper.get("cited_by_count") or 0))
                specificity = local / ((cites + 10) ** 0.3)
                scored_rows.append(((specificity, local, cites, n_oid), row))
        scored_rows.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[0][3]))
        top_rows = [row for _, row in scored_rows[:K]]
        accepted, candidates = self._admit_openalex_rows(top_rows, select=select)
        self.audit.append({"operation": "cocitation_hop", "provider": "openalex",
                           "seed_count": len(seed_oids), "candidates": len(scored_rows),
                           "returned": len(accepted),
                           **({"eligible_new": len(candidates)} if select is not None else {})})
        return pd.DataFrame(accepted, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def citation_hop(self, seed_url, K=30, direction="both", *, select=None, sort_by_citations=False):
        """Traverse graph edges, then hydrate arXiv neighbors under the source policy."""
        key = normalize_url(seed_url)
        if key not in self.sources or not self._safe_url(seed_url):
            raise GuardError("Citation hop requires an already admitted source")
        if type(K) is not int or not 1 <= K <= 30 or direction not in {
                "both", "references", "citations"}:
            raise GuardError("Invalid citation-hop bounds")
        if self.search_backend == "openalex":
            return self._citation_hop_openalex(
                key, K, direction, select=select, sort_by_citations=sort_by_citations)
        aid = arxiv_id(self.sources[key]["url"])
        if not aid:
            raise GuardError("Citation hop requires an arXiv seed")
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        seed = self._graph_get(f"works/https://doi.org/10.48550/arXiv.{aid}")
        if seed is not None and not re.fullmatch(r"https://openalex.org/W\d+", str(seed.get("id", ""))):
            raise GuardError("Invalid OpenAlex seed identifier")
        directions = ("references", "citations") if direction == "both" else (direction,)
        ids, edges = [], []
        missing = seed is None
        for index, edge_direction in enumerate(directions):
            if missing:
                break
            limit = K // len(directions) + (index < K % len(directions))
            if not limit:
                continue
            if edge_direction == "references":
                references = seed.get("referenced_works", [])
                if not isinstance(references, list):
                    raise GuardError("Invalid OpenAlex references")
                ref_limit = max(limit, 50) if sort_by_citations else limit
                references = [r for r in references if isinstance(r, str)
                              and re.fullmatch(r"https://openalex.org/W\d+", r)][:ref_limit]
                if not references:
                    continue
                work_filter = "openalex_id:" + "|".join(references)
            else:
                work_filter = "cites:" + seed["id"]
            params = {
                "filter": work_filter, "per_page": limit,
                "select": "id,title,doi,locations",
            }
            if sort_by_citations:
                params["sort"] = "cited_by_count:desc"
            payload = self._graph_get("works", params)
            if payload is None or not isinstance(payload.get("results"), list):
                raise GuardError("Invalid citation graph response")
            for paper in payload["results"][:limit]:
                if not isinstance(paper, dict):
                    continue
                neighbor = self._openalex_arxiv_id(paper)
                if not neighbor:
                    continue
                url = f"https://arxiv.org/abs/{neighbor}"
                if (neighbor == aid or not self._safe_url(url)
                        or self.policy.is_blocked(url, str(paper.get("title", "")))):
                    continue
                if neighbor not in ids:
                    ids.append(neighbor)
                edges.append({"arxiv_id": neighbor, "direction": edge_direction})
        accepted, candidates = self._hydrate_arxiv_neighbors(ids, select=select)
        self.audit.append({"operation": "citation_hop", "seed_url": key,
                           "provider": "openalex", "direction": direction,
                           "edges": edges, "accepted": len(accepted), "seed_missing": missing,
                           **({"eligible_new": len(candidates)} if select is not None else {})})
        return pd.DataFrame(accepted, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def _hydrate_arxiv_neighbors(self, ids, *, select=None):
        """Hydrate arXiv metadata for candidate IDs and enforce policy/cutoff admission."""
        accepted, candidates = [], {}
        existing_ids = {arxiv_id(row["url"]) for row in self.sources.values()} if select else set()
        if ids:
            response = self._get("https://export.arxiv.org/api/query", params={
                "id_list": ",".join(ids), "max_results": len(ids),
            })
            tree = ElementTree.fromstring(response.content)
            for entry in tree.findall(ATOM + "entry"):
                row = {
                    "url": entry.findtext(ATOM + "id", ""),
                    "title": " ".join(entry.findtext(ATOM + "title", "").split()),
                    "snippet": " ".join(entry.findtext(ATOM + "summary", "").split()),
                    "date": entry.findtext(ATOM + "published", ""),
                }
                neighbor = arxiv_id(row["url"])
                if (neighbor not in ids or urlsplit(row["url"]).hostname not in {"arxiv.org", "www.arxiv.org"}
                        or not row["title"] or not row["snippet"]):
                    continue
                if select is not None:
                    if neighbor not in existing_ids and self._eligible(row):
                        candidates.setdefault(neighbor, row)
                elif self._admit(row) and normalize_url(row["url"]) not in {
                        normalize_url(r["url"]) for r in accepted}:
                    accepted.append(self.sources[normalize_url(row["url"])])
        if select is not None and candidates:
            rows = [candidates[nid] for nid in ids if nid in candidates]
            chosen = tuple(select(rows))
            if len(set(chosen)) != len(chosen) or any(type(i) is not int or not 0 <= i < len(rows) for i in chosen):
                raise GuardError("Invalid citation-hop candidate selection")
            for i in chosen:
                if self._admit(rows[i]):
                    accepted.append(self.sources[normalize_url(rows[i]["url"])])
        return accepted, candidates

    def cocitation_hop(self, seed_urls, K=24, *, select=None):
        """Find sub-field seminal arXiv references co-cited by multiple admitted seeds."""
        if not seed_urls or type(K) is not int or not 1 <= K <= 30:
            raise GuardError("Invalid co-citation hop bounds")
        if self.search_backend == "openalex":
            return self._cocitation_hop_openalex(seed_urls, K, select=select)
        seed_aids = []
        for seed_url in seed_urls:
            key = normalize_url(seed_url)
            if key not in self.sources or not self._safe_url(seed_url):
                raise GuardError("Citation hop requires an already admitted source")
            aid = arxiv_id(self.sources[key]["url"])
            if not aid:
                raise GuardError("Citation hop requires an arXiv seed")
            if aid not in seed_aids:
                seed_aids.append(aid)
                if len(seed_aids) >= 10:
                    break
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        seed_payload = self._graph_get("works", {
            "filter": "doi:" + "|".join(f"https://doi.org/10.48550/arXiv.{a}" for a in seed_aids),
            "per_page": len(seed_aids),
            "select": "id,doi,referenced_works",
        })
        if seed_payload is None or not isinstance(seed_payload.get("results"), list):
            raise GuardError("Invalid citation graph response")
        co_counts = {}
        for work in seed_payload["results"]:
            if not isinstance(work, dict):
                continue
            refs = work.get("referenced_works") or []
            if not isinstance(refs, list):
                raise GuardError("Invalid OpenAlex references")
            for ref in {r for r in refs if isinstance(r, str) and re.fullmatch(r"https://openalex.org/W\d+", r)}:
                co_counts[ref] = co_counts.get(ref, 0) + 1
        top_refs = [r for r, _ in sorted(co_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:50]]
        seed_aid_set = set(seed_aids)
        existing_ids = {arxiv_id(row["url"]) for row in self.sources.values()} if select else set()
        scored = {}
        if top_refs:
            meta_payload = self._graph_get("works", {
                "filter": "openalex_id:" + "|".join(top_refs),
                "per_page": len(top_refs),
                "select": "id,title,doi,locations,cited_by_count",
            })
            if meta_payload is None or not isinstance(meta_payload.get("results"), list):
                raise GuardError("Invalid citation graph response")
            for paper in meta_payload["results"]:
                if not isinstance(paper, dict):
                    continue
                neighbor = self._openalex_arxiv_id(paper)
                if not neighbor or neighbor in seed_aid_set or (select is not None and neighbor in existing_ids):
                    continue
                url = f"https://arxiv.org/abs/{neighbor}"
                if not self._safe_url(url) or self.policy.is_blocked(url, str(paper.get("title", ""))):
                    continue
                local = co_counts.get(str(paper.get("id", "")), 1)
                cites = max(0, int(paper.get("cited_by_count") or 0))
                specificity = local / ((cites + 10) ** 0.3)
                rank_key = (specificity, local, cites)
                if neighbor not in scored or rank_key > scored[neighbor]:
                    scored[neighbor] = rank_key
        ids = [n for n, _ in sorted(scored.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2], kv[0]))[:K]]
        accepted, candidates = self._hydrate_arxiv_neighbors(ids, select=select)
        self.audit.append({"operation": "cocitation_hop", "seed_count": len(seed_aids),
                           "candidates": len(scored), "returned": len(accepted),
                           **({"eligible_new": len(candidates)} if select is not None else {})})
        return pd.DataFrame(accepted, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def _paper_get(self, url, max_bytes):
        """Follow at most three redirects, restricted to policy-allowed arXiv hosts."""
        for _ in range(4):
            if (urlsplit(url).hostname not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
                    or not self._safe_url(url)):
                raise GuardError("Blocked full-text target")
            response = self._get(url, allow_redirect_response=True, allow_missing=True,
                                 max_response_bytes=max_bytes)
            if not response.is_redirect:
                return response
            url = urljoin(url, response.headers.get("location", ""))
        raise GuardError("Full-text redirect limit reached")

    def _read_pdf(self, raw_id):
        """Download a bounded PDF and parse it in a resource-limited subprocess."""
        from .pdf_text import MAX_PDF_BYTES
        response = self._paper_get(f"https://arxiv.org/pdf/{raw_id}", MAX_PDF_BYTES)
        if response.status_code == 404:
            return "", "pdf_missing"
        if not response.content.startswith(b"%PDF-"):
            return "", "not_pdf"
        try:
            result = subprocess.run(
                [sys.executable, "-m", "experiments.deepscholar_baseline.pdf_text"],
                input=response.content, capture_output=True, timeout=30, check=True,
            )
            extracted = json.loads(result.stdout)
        except (subprocess.SubprocessError, ValueError):
            return "", "pdf_parse_failed"
        if self.policy.is_blocked(str(response.url), str(extracted.get("title", ""))):
            raise GuardError("Blocked PDF title")
        return str(extracted.get("text", "")), "pdf"

    def read_fulltext(self, seed_url, candidate_urls=()):
        """Read bounded arXiv HTML sections, falling back to a bounded PDF excerpt."""
        key = normalize_url(seed_url)
        if key not in self.sources:
            raise GuardError("Full-text read requires an already admitted source")
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        seed = self.sources[key]
        raw_id = str(seed.get("url", "")).rstrip("/").split("/abs/")[-1] or arxiv_id(seed_url)
        html_url = f"https://arxiv.org/html/{raw_id}"
        if not self._safe_url(html_url):
            raise GuardError("Blocked full-text target")
        response = self._paper_get(html_url, 5 * 1024 * 1024)
        extracted = ""
        fulltext_format = "unavailable"
        if response.status_code == 200 and "<section" in response.text:
            soup = BeautifulSoup(response.text, "html.parser")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            if self.policy.is_blocked(html_url, title):
                raise GuardError("Blocked final source/title")
            for tag in soup(["script", "style", "nav", "footer", "figure", "table"]):
                tag.decompose()
            sections = [
                s for s in soup.find_all("section")
                if s.find_parent("section") is None and "bib" not in " ".join(s.get("class", [])).lower()
            ]
            chunks = []
            keywords = ("result", "compar", "discussion", "conclu", "limit", "method", "proposed", "experiment")
            for sec in sections:
                head = sec.find(["h1", "h2", "h3", "h4"])
                htext = head.get_text(" ", strip=True).lower() if head else ""
                if any(k in htext for k in keywords):
                    text = sec.get_text(" ", strip=True)
                    if len(text) > 120:
                        chunks.append(text[:1600])
                if sum(len(c) for c in chunks) >= 3200:
                    break
            extracted = " ".join(chunks)[:3200].replace("{", "(").replace("}", ")")
        html_extracted = bool(extracted)
        if html_extracted:
            fulltext_format = "html"
        else:
            extracted, fulltext_format = self._read_pdf(raw_id)
        if extracted:
            self.fulltext[key] = extracted
        self.audit.append({"operation": "read_fulltext", "seed_url": key,
                           "html_extracted": html_extracted, "format": fulltext_format,
                           "excerpt_chars": len(extracted)})
        ordered_keys = [key]
        for u in candidate_urls:
            ckey = normalize_url(u)
            if ckey in self.sources and ckey not in ordered_keys:
                ordered_keys.append(ckey)
        rows = [dict(self.sources[k]) for k in ordered_keys[:10]]
        for row in rows:
            body = self.fulltext.get(normalize_url(row["url"]))
            if body:
                row["snippet"] += f"\n[Full-Text Evidence] {body}"
        return pd.DataFrame(rows, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def record_finding(self, url, claim, quote):
        """Store a source-linked claim only when its quote occurs in original evidence."""
        key = normalize_url(url)
        if key not in self.sources:
            return False
        quote = " ".join(quote.split())
        evidence = " ".join((self.sources[key]["snippet"] + " " + self.fulltext.get(key, "")).split())
        if not quote or quote not in evidence:
            return False
        self.findings.append({"source_url": self.sources[key]["url"], "claim": claim, "quote": quote})
        return True
