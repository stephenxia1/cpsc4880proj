"""Audited adapters; one explicit, paced retry for arXiv and citation-graph GET timeouts."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import ipaddress
import re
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

ATOM = "{http://www.w3.org/2005/Atom}"
COLUMNS = ["title", "url", "snippet", "date"]
S2_HOST = "api.semanticscholar.org"
# Reference lists come from the Semantic Scholar graph, which merges a paper's arXiv and
# published versions, so a reference to the journal version still resolves to its arXiv id.
S2_REFERENCES = "https://" + S2_HOST + "/graph/v1/paper/arXiv:{aid}/references"
S2_REFERENCE_LIMIT = 100  # references read per seed; a longer list is truncated and audited
ARXIV_ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7}")
HOP_RESULTS_MAX = 50  # same per-action ceiling as an arXiv search
# Semantic Scholar throttles bursts with 429s even for keyed clients. Unlike arXiv (where a 429
# stays terminal), wait and retry a few times; every attempt is a charged, audited physical
# attempt, and the total wait is bounded (about two minutes) before the 429 becomes terminal.
S2_RATE_LIMIT_BACKOFF = (4, 8, 16, 32, 60)


class _RateLimited(Exception):
    def __init__(self, retry_after):
        super().__init__("rate limited")
        self.retry_after = retry_after


class Retrieval:
    def __init__(self, request, ledger, *, enable_web=False, tavily_key=None, client=None,
                 arxiv_interval=None, clock=time.monotonic, sleep=time.sleep,
                 s2_key=None, s2_interval=None):
        self.request, self.ledger, self.enable_web, self.tavily_key = request, ledger, enable_web, tavily_key
        self.s2_key = s2_key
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
        self.audit = []
        self.arxiv_interval = (3.0 if client is None else 0.0) if arxiv_interval is None else arxiv_interval
        # Semantic Scholar's keyed limit is one request per second.
        self.s2_interval = (1.0 if client is None else 0.0) if s2_interval is None else s2_interval
        self.clock, self.sleep = clock, sleep
        self.last_arxiv_end = None
        self.last_s2_end = None
        self.request_lock = threading.RLock()
        # Citation hops: depth of every admitted source (fewest citation links from a
        # search result, which is depth 0), seeds already expanded, and one record per hop.
        self.hop_depth = {}
        self.expanded = set()
        self.hop_log = []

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

    def _admit(self, row, depth=0):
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
        key = normalize_url(url)
        self.sources[key] = dict(row)
        self.hop_depth[key] = min(self.hop_depth.get(key, depth), depth)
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

    def _request(self, method, url, *, allow_redirect_response=False, allow_missing=False, **kwargs):
        host = urlsplit(url).hostname
        retryable = method == "GET" and host in {"export.arxiv.org", S2_HOST}
        timeout_retried = False
        backoff = list(S2_RATE_LIMIT_BACKOFF) if method == "GET" and host == S2_HOST else []
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._request_once(
                    method, url, allow_redirect_response=allow_redirect_response,
                    allow_missing=allow_missing, rate_limit_retry=bool(backoff),
                    retry_timeout=retryable and not timeout_retried, attempt=attempt, **kwargs)
            except (httpx.ReadTimeout, httpx.ConnectTimeout):
                # _request_once only propagates the first retryable timeout.
                # Hold the shared lock while waiting, preserving provider pacing.
                timeout_retried = True
                with self.request_lock:
                    self.sleep(max(3.0, self.arxiv_interval))
            except _RateLimited as limited:
                wait = min(60.0, max(float(backoff.pop(0)), limited.retry_after or 0.0))
                with self.request_lock:
                    self.sleep(wait)

    def _request_once(self, method, url, *, allow_redirect_response=False, allow_missing=False,
                      retry_timeout=False, rate_limit_retry=False, attempt=1, **kwargs):
        host = urlsplit(url).hostname
        provider = ("arxiv" if host == "export.arxiv.org" else "semantic_scholar" if host == S2_HOST
                    else "tavily" if host == "api.tavily.com" else "web_read")
        with self.request_lock:
            self.ledger._check()
            last, interval = ((self.last_arxiv_end, self.arxiv_interval) if provider == "arxiv" else
                              (self.last_s2_end, self.s2_interval) if provider == "semantic_scholar" else
                              (None, 0.0))
            if last is not None:
                wait = interval - (self.clock() - last)
                if wait > 0:
                    self.sleep(wait)
            self.ledger.retrieval("tavily_search" if provider == "tavily" else
                                  "citation_graph" if provider == "semantic_scholar" else "http_get")
            started = self.clock()
            record = {"operation": "http", "provider": provider, "method": method,
                      "started_at": datetime.now(timezone.utc).isoformat(),
                      "attempt": attempt}
            try:
                response = self.client.request(method, url, **kwargs)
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
                elif provider == "semantic_scholar":
                    self.last_s2_end = self.clock()
            record.update(status=response.status_code, elapsed_seconds=round(self.clock()-started, 3),
                          retry_after_seconds=self._retry_after(response.headers.get("retry-after")))
            if response.status_code == 429 and rate_limit_retry:
                record["will_retry"] = True
                self.audit.append(record)
                with self.ledger.lock:
                    self.ledger.events.append({"kind": "provider_rate_limit_retry", **record})
                    self.ledger._record("provider_rate_limit_retry")
                raise _RateLimited(record["retry_after_seconds"])
            self.audit.append(record)
            if response.status_code in {401, 403, 429} or response.status_code >= 500:
                # Stop, do not hold a GPU through a cooldown/retry. Record the
                # provider's requested cooldown for a subsequent authorized run.
                self.ledger.provider_failure(record)
            if not (allow_redirect_response and response.is_redirect) and not (
                    allow_missing and response.status_code == 404):
                response.raise_for_status()
            return response

    def _get(self, url, *, allow_redirect_response=False, allow_missing=False, **kwargs):
        return self._request("GET", url, allow_redirect_response=allow_redirect_response,
                             allow_missing=allow_missing, **kwargs)

    @staticmethod
    def _atom_rows(content):
        tree = ElementTree.fromstring(content)
        return [{
            "url": entry.findtext(ATOM + "id", ""),
            "title": " ".join(entry.findtext(ATOM + "title", "").split()),
            "snippet": " ".join(entry.findtext(ATOM + "summary", "").split()),
            "date": entry.findtext(ATOM + "published", ""),
        } for entry in tree.findall(ATOM + "entry")]

    def search(self, corpus, query, K=10, **kwargs):
        corpus = self._corpus(corpus)
        if type(K) is not int or K <= 0 or K > 100:
            raise GuardError("Invalid search result count")
        if hasattr(self.ledger, "acquire_query"):
            if corpus != "ARXIV" or K > 50:
                raise GuardError("Matched comparison requires arXiv and at most 50 results")
            self.ledger.acquire_query()
        if corpus == "ARXIV":
            params = {"search_query": query, "start": 0, "max_results": K}
            cutoff = kwargs.get("end_date")
            # Bound retrieval on the provider side too; the local admission check
            # below remains authoritative and uses the request's strict cutoff.
            if self.request.cutoff:
                day = self.request.cutoff.replace("-", "")
                params["search_query"] = f"({query}) AND submittedDate:[000001010000 TO {day}0000]"
            response = self._get("https://export.arxiv.org/api/query", params=params)
            rows = self._atom_rows(response.content)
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
        accepted = [
            row for row in rows[:K]
            if (corpus != "ARXIV" or urlsplit(row["url"]).hostname in {"arxiv.org", "www.arxiv.org"})
            and self._admit(row)
        ]
        # Do not log rejected text, query contents, titles, or provider keys.
        self.audit.append({"operation": "search", "corpus": corpus,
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

    def citation_hop(self, seed_url, *, max_depth, K=HOP_RESULTS_MAX):
        """Admit the arXiv papers an admitted seed paper cites; one acquisition action.

        The reference list comes from the Semantic Scholar graph. Each cited paper's
        title, abstract and date come from arXiv itself, so hop rows pass exactly the
        same admission policy (blocked sources, date cutoff) as search rows. A cited
        paper sits one citation link deeper than its seed. Search results are depth 0,
        and a paper reached more than one way keeps its smallest depth. Only backward
        references are followed, never forward citations, so a hop cannot reach a paper
        newer than its seed. Returns the cited papers that are in the pool, in
        reference-list order, in the arXiv search frame format.
        """
        key = normalize_url(seed_url)
        if key not in self.sources:
            raise GuardError("Citation hop requires an already admitted seed")
        if type(max_depth) is not int or max_depth < 1:
            raise GuardError("Invalid maximum citation-hop depth")
        if type(K) is not int or not 0 < K <= HOP_RESULTS_MAX:
            raise GuardError("Invalid citation-hop result count")
        depth = self.hop_depth.get(key, 0)
        if depth >= max_depth:
            raise GuardError("Citation hop beyond the configured maximum depth")
        if key in self.expanded:
            raise GuardError("This seed's references were already followed")
        aid = arxiv_id("https://" + key)
        if not aid:
            raise GuardError("Citation hop requires an arXiv seed")
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        self.expanded.add(key)
        headers = {"x-api-key": self.s2_key} if self.s2_key else {}
        response = self._get(S2_REFERENCES.format(aid=aid), allow_missing=True, headers=headers,
                             params={"fields": "externalIds,title", "limit": S2_REFERENCE_LIMIT})
        found = response.status_code != 404
        body = response.json() if found else {}
        references = body.get("data") or []
        cited = []
        for item in references:
            paper = (item or {}).get("citedPaper") or {}
            ref = str((paper.get("externalIds") or {}).get("ArXiv") or "").strip()
            if ARXIV_ID.fullmatch(ref) and ref != aid and ref not in cited:
                cited.append(ref)
        resolvable = len(cited)
        cited = cited[:K]
        new = [ref for ref in cited if f"arxiv.org/abs/{ref}" not in self.sources]
        accepted_new = 0
        if new:
            response = self._get("https://export.arxiv.org/api/query",
                                 params={"id_list": ",".join(new), "max_results": len(new)})
            wanted = set(new)
            for row in self._atom_rows(response.content):
                parts, ref = urlsplit(row["url"]), arxiv_id(row["url"])
                # id_list reports unknown ids as entries under /api/errors; skip those.
                if (parts.hostname in {"arxiv.org", "www.arxiv.org"} and parts.path.startswith("/abs/")
                        and ref in wanted and self._admit(row, depth + 1)):
                    wanted.discard(ref)
                    accepted_new += 1
        rows, cited_keys = [], []
        for ref in cited:
            ref_key = f"arxiv.org/abs/{ref}"
            if ref_key in self.sources:
                self.hop_depth[ref_key] = min(self.hop_depth.get(ref_key, depth + 1), depth + 1)
                rows.append(self.sources[ref_key])
                cited_keys.append(ref_key)
        self.hop_log.append({"seed_url": key, "seed_depth": depth, "cited_urls": cited_keys})
        # Like search audits, no URLs, titles or query text outside RESTRICTED artifacts.
        self.audit.append({
            "operation": "citation_hop", "seed_depth": depth, "result_depth": depth + 1,
            "seed_in_citation_graph": found, "references_returned": len(references),
            "references_truncated": bool(body.get("next")), "arxiv_resolvable": resolvable,
            "requested_new": len(new), "accepted_new": accepted_new,
            "already_in_pool": len(cited) - len(new), "returned": len(rows),
        })
        return pd.DataFrame(rows, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})
