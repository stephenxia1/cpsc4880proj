"""Audited adapters; paced, bounded retries for arXiv and citation-graph GET timeouts and 429s."""

from datetime import datetime, timezone
import difflib
from email.utils import parsedate_to_datetime
import ipaddress
import re
import unicodedata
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
S2_GRAPH = "https://" + S2_HOST + "/graph/v1/paper/"
S2_SEARCH = S2_GRAPH + "search"
S2_REFERENCE_LIMIT = 100  # references read per seed; a longer list is truncated and audited
S2_PAPER_FIELDS = "title,abstract,externalIds,publicationDate,year,url"
CORPORA = ("arxiv", "semantic_scholar", "openalex")
OA_HOST = "api.openalex.org"
OA_WORKS = "https://" + OA_HOST + "/works"
OA_SELECT = ("id,doi,display_name,publication_date,publication_year,abstract_inverted_index,"
             "locations,referenced_works")
OA_REFERENCE_LIMIT = 100  # cited works fetched per hop (one batched request)
OA_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)$", re.IGNORECASE)
# Title fallback (arXiv corpus): a reference without an arXiv link is looked up on arXiv by
# title and admitted only if the title matches closely, the first author's surname is among
# the arXiv paper's authors, and the years are within two (titles alone collide).
TITLE_BATCH = 6
TITLE_LOOKUPS_MAX = 48
TITLE_SIMILARITY_MIN = 0.9
TITLE_YEARS_MAX_APART = 2
ARXIV_ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7}")
HOP_RESULTS_MAX = 50  # same per-action ceiling as an arXiv search
# Semantic Scholar throttles bursts with 429s even for keyed clients (from Bouchet on
# 2026-11-22, a third to two thirds of requests spaced 4 s apart). Unlike arXiv (where a 429
# stays terminal), wait and retry; every attempt is a charged, audited physical attempt, and
# the total wait is bounded (about four minutes) before the 429 becomes terminal.
S2_RATE_LIMIT_BACKOFF = (5, 10, 20, 40, 60, 60, 60)
# arXiv asks for one request every three seconds; a shared cluster address can still draw a
# 429. Wait out a short throttle (about four minutes in all), then stop as before.
ARXIV_RATE_LIMIT_BACKOFF = (15, 30, 60, 60, 60)


class _RateLimited(Exception):
    def __init__(self, retry_after):
        super().__init__("rate limited")
        self.retry_after = retry_after


def _norm_title(text):
    """Lowercase ASCII words only, for comparing titles across catalogs."""
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def _surname(name):
    parts = _norm_title(name).split()
    return parts[-1] if parts else ""


class Retrieval:
    def __init__(self, request, ledger, *, enable_web=False, tavily_key=None, client=None,
                 arxiv_interval=None, clock=time.monotonic, sleep=time.sleep,
                 s2_key=None, s2_interval=None, corpus="arxiv", openalex_key=None,
                 openalex_interval=None):
        self.request, self.ledger, self.enable_web, self.tavily_key = request, ledger, enable_web, tavily_key
        self.s2_key = s2_key
        if corpus not in CORPORA:
            raise GuardError("Unknown evidence corpus")
        if request.benchmark == "deepscholar" and corpus != "arxiv":
            raise GuardError("DeepScholar-Bench requires arXiv-only evidence")
        self.corpus = corpus
        self.s2_ids = {}  # admitted source -> Semantic Scholar paperId, for citation lookups
        self.openalex_key = openalex_key
        self.oa_ids, self.oa_refs = {}, {}  # admitted source -> OpenAlex work id / cited work ids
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
        # OpenAlex allows about ten requests a second.
        self.oa_interval = (0.2 if client is None else 0.0) if openalex_interval is None else openalex_interval
        self.last_oa_end = None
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
        retryable = method == "GET" and host in {"export.arxiv.org", S2_HOST, OA_HOST}
        timeout_retried = False
        backoff = (list(S2_RATE_LIMIT_BACKOFF) if method == "GET" and host in {S2_HOST, OA_HOST}
                   else list(ARXIV_RATE_LIMIT_BACKOFF) if method == "GET" and host == "export.arxiv.org"
                   else [])
        attempt = 0
        while True:
            attempt += 1
            # One paced retry for a timeout; on arXiv, further timeouts draw on the same bounded
            # backoff as its 429s (a slow, throttled arXiv answers both ways).
            retry_timeout = retryable and (not timeout_retried or (host == "export.arxiv.org" and bool(backoff)))
            try:
                return self._request_once(
                    method, url, allow_redirect_response=allow_redirect_response,
                    allow_missing=allow_missing, rate_limit_retry=bool(backoff),
                    retry_timeout=retry_timeout, attempt=attempt, **kwargs)
            except (httpx.ReadTimeout, httpx.ConnectTimeout):
                # _request_once only propagates a timeout it was told to retry.
                # Hold the shared lock while waiting, preserving provider pacing.
                wait = float(backoff.pop(0)) if timeout_retried else max(3.0, self.arxiv_interval)
                timeout_retried = True
                with self.request_lock:
                    self.sleep(wait)
            except _RateLimited as limited:
                wait = min(60.0, max(float(backoff.pop(0)), limited.retry_after or 0.0))
                with self.request_lock:
                    self.sleep(wait)

    def _request_once(self, method, url, *, allow_redirect_response=False, allow_missing=False,
                      retry_timeout=False, rate_limit_retry=False, attempt=1, **kwargs):
        host = urlsplit(url).hostname
        provider = ("arxiv" if host == "export.arxiv.org" else "semantic_scholar" if host == S2_HOST
                    else "openalex" if host == OA_HOST else "tavily" if host == "api.tavily.com"
                    else "web_read")
        with self.request_lock:
            self.ledger._check()
            last, interval = ((self.last_arxiv_end, self.arxiv_interval) if provider == "arxiv" else
                              (self.last_s2_end, self.s2_interval) if provider == "semantic_scholar" else
                              (self.last_oa_end, self.oa_interval) if provider == "openalex" else
                              (None, 0.0))
            if last is not None:
                wait = interval - (self.clock() - last)
                if wait > 0:
                    self.sleep(wait)
            self.ledger.retrieval("tavily_search" if provider == "tavily" else
                                  "citation_graph" if provider == "semantic_scholar" else
                                  "paper_index" if provider == "openalex" else "http_get")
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
                elif provider == "openalex":
                    self.last_oa_end = self.clock()
            record.update(status=response.status_code, elapsed_seconds=round(self.clock()-started, 3),
                          retry_after_seconds=self._retry_after(response.headers.get("retry-after")))
            # An OpenAlex 429 that names the daily budget will not clear by waiting.
            budget_spent = provider == "openalex" and "budget" in response.text.lower()
            if response.status_code == 429 and rate_limit_retry and not budget_spent:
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
    def _atom_rows(content, authors=False):
        tree = ElementTree.fromstring(content)
        rows = []
        for entry in tree.findall(ATOM + "entry"):
            row = {
                "url": entry.findtext(ATOM + "id", ""),
                "title": " ".join(entry.findtext(ATOM + "title", "").split()),
                "snippet": " ".join(entry.findtext(ATOM + "summary", "").split()),
                "date": entry.findtext(ATOM + "published", ""),
            }
            if authors:
                row["authors"] = [a.findtext(ATOM + "name", "") for a in entry.findall(ATOM + "author")]
            rows.append(row)
        return rows

    def _s2_headers(self):
        return {"x-api-key": self.s2_key} if self.s2_key else {}

    @staticmethod
    def _s2_row(paper):
        """A Semantic Scholar paper as a source row, or None without a title and abstract.

        arXiv papers keep their canonical abstract URL; others use their DOI, then their
        Semantic Scholar page. `_s2_id` (removed before admission) keeps the paperId.
        """
        title, abstract = " ".join((paper.get("title") or "").split()), " ".join((paper.get("abstract") or "").split())
        if not title or not abstract:
            return None
        ids = paper.get("externalIds") or {}
        aid = str(ids.get("ArXiv") or "").strip()
        if ARXIV_ID.fullmatch(aid):
            url = f"http://arxiv.org/abs/{aid}"
        elif ids.get("DOI"):
            url = f"https://doi.org/{ids['DOI']}"
        elif paper.get("paperId"):
            url = paper.get("url") or f"https://www.semanticscholar.org/paper/{paper['paperId']}"
        else:
            return None
        date = paper.get("publicationDate") or (f"{paper['year']}-01-01" if paper.get("year") else "")
        return {"url": url, "title": title, "snippet": abstract, "date": date, "_s2_id": paper.get("paperId")}

    def _admit_wide(self, row, depth=0):
        """Admit a Semantic Scholar or OpenAlex row, keeping its ids for citation hops."""
        pid, oa_id, oa_refs = row.pop("_s2_id", None), row.pop("_oa_id", None), row.pop("_oa_refs", None)
        if not self._admit(row, depth):
            return False
        key = normalize_url(row["url"])
        if pid:
            self.s2_ids[key] = pid
        if oa_id:
            self.oa_ids[key] = oa_id
            self.oa_refs[key] = oa_refs
        return True

    def _oa_params(self, **params):
        if self.openalex_key:
            params["api_key"] = self.openalex_key
        return params

    @staticmethod
    def _oa_row(work):
        """An OpenAlex work as a source row, or None without a title and abstract.

        arXiv works keep their abstract URL, others use their DOI, then their OpenAlex page.
        `_oa_id` and `_oa_refs` (removed before admission) keep the work id and cited works.
        """
        index = work.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, positions in index.items() for pos in positions)
        abstract = " ".join(" ".join(word for _, word in words).split())
        title = " ".join((work.get("display_name") or "").split())
        if not title or not abstract or not work.get("id"):
            return None
        aid = None
        for location in work.get("locations") or []:
            aid = arxiv_id(str((location or {}).get("landing_page_url") or ""))
            if aid:
                break
        doi = str(work.get("doi") or "")
        match = OA_ARXIV_DOI.search(doi)
        aid = aid or (match.group(1) if match and ARXIV_ID.fullmatch(match.group(1)) else None)
        url = f"http://arxiv.org/abs/{aid}" if aid else (doi if doi.startswith("https://doi.org/") else work["id"])
        date = work.get("publication_date") or (f"{work['publication_year']}-01-01" if work.get("publication_year") else "")
        refs = [str(r).rsplit("/", 1)[-1] for r in work.get("referenced_works") or []]
        return {"url": url, "title": title, "snippet": abstract, "date": date,
                "_oa_id": str(work["id"]).rsplit("/", 1)[-1], "_oa_refs": refs}

    def _oa_search(self, query, K):
        # OpenAlex treats quoted text as an exact phrase and requires every term to match;
        # an empty result is retried once as an OR of the terms (as mot/tools.py does).
        query = " ".join(query.replace('"', " ").replace("\u201c", " ").replace("\u201d", " ").split())
        params = self._oa_params(search=query, filter="has_abstract:true", select=OA_SELECT, **{"per-page": K})
        works = self._get(OA_WORKS, params=params).json().get("results") or []
        terms = list(dict.fromkeys(t for t in re.split(r"[\s()]+", query.lower()) if t))
        if not works and len(terms) > 1:
            params["search"] = " OR ".join(terms)
            works = self._get(OA_WORKS, params=params).json().get("results") or []
        return [r for r in map(self._oa_row, works) if r]

    def search(self, corpus, query, K=10, **kwargs):
        corpus = self._corpus(corpus)
        if type(K) is not int or K <= 0 or K > 100:
            raise GuardError("Invalid search result count")
        if hasattr(self.ledger, "acquire_query"):
            if corpus != "ARXIV" or K > 50:
                raise GuardError("Matched comparison requires arXiv and at most 50 results")
            self.ledger.acquire_query()
        wide = corpus == "ARXIV" and self.corpus != "arxiv"
        if wide and self.corpus == "openalex":
            # Wide-corpus mode serves every arm's paper search from one index (OpenAlex or
            # Semantic Scholar), so all arms and citation hops draw on the same papers.
            rows = self._oa_search(query, K)
        elif wide:
            response = self._get(S2_SEARCH, headers=self._s2_headers(),
                                 params={"query": query, "limit": K, "fields": S2_PAPER_FIELDS})
            rows = [r for r in map(self._s2_row, response.json().get("data") or []) if r]
        elif corpus == "ARXIV":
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
        accepted = []
        for row in rows[:K]:
            if wide:
                if self._admit_wide(row):
                    accepted.append(row)
            elif ((corpus != "ARXIV" or urlsplit(row["url"]).hostname in {"arxiv.org", "www.arxiv.org"})
                    and self._admit(row)):
                accepted.append(row)
        # Do not log rejected text, query contents, titles, or provider keys.
        self.audit.append({"operation": "search", "corpus": self.corpus.upper() if wide else corpus,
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
        """Admit the papers an admitted seed paper cites; one acquisition action.

        The reference list comes from the Semantic Scholar graph. In the arXiv corpus a cited
        paper is admitted only from arXiv itself (title, abstract, date), found by its linked
        arXiv id or, failing that, by a verified title search, so hop rows pass exactly the
        same admission policy as search rows. In the Semantic Scholar corpus every cited paper
        with an abstract is admitted, as wide-corpus searches admit them. A cited paper sits one
        citation link deeper than its seed; search results are depth 0, and a paper reached more
        than one way keeps its smallest depth. Only backward references are followed, never
        forward citations, so a hop cannot reach a paper newer than its seed. Returns the cited
        papers that are in the pool, in reference-list order, in the arXiv search frame format.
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
        if self.corpus == "openalex":
            ident = self.oa_ids.get(key)
        else:
            ident = self.s2_ids.get(key) or (f"arXiv:{aid}" if aid else None)
        if not ident:
            raise GuardError("Citation hop requires a seed the citation graph can identify")
        if hasattr(self.ledger, "acquire_query"):
            self.ledger.acquire_query()
        self.expanded.add(key)
        if self.corpus == "openalex":
            record = {"operation": "citation_hop", "corpus": self.corpus, "seed_depth": depth,
                      "result_depth": depth + 1}
            keys = self._hop_openalex(key, ident, depth, K, record)
            return self._hop_result(key, depth, keys, record)
        fields = S2_PAPER_FIELDS if self.corpus == "semantic_scholar" else "externalIds,title,year,authors"
        response = self._get(S2_GRAPH + ident + "/references", allow_missing=True,
                             headers=self._s2_headers(),
                             params={"fields": fields, "limit": S2_REFERENCE_LIMIT})
        found = response.status_code != 404
        body = response.json() if found else {}
        papers = [(item or {}).get("citedPaper") or {} for item in body.get("data") or []]
        # Like search audits, no URLs, titles or query text outside RESTRICTED artifacts.
        record = {"operation": "citation_hop", "corpus": self.corpus, "seed_depth": depth,
                  "result_depth": depth + 1, "seed_in_citation_graph": found,
                  "references_returned": len(papers), "references_truncated": bool(body.get("next"))}
        if self.corpus == "semantic_scholar":
            keys = self._hop_semantic_scholar(papers, key, depth, K, record)
        else:
            keys = self._hop_arxiv(papers, aid, depth, K, record)
        return self._hop_result(key, depth, keys, record)

    def _hop_result(self, key, depth, keys, record):
        for ref_key in keys:
            self.hop_depth[ref_key] = min(self.hop_depth.get(ref_key, depth + 1), depth + 1)
        rows = [self.sources[ref_key] for ref_key in keys]
        record["returned"] = len(rows)
        self.hop_log.append({"seed_url": key, "seed_depth": depth, "cited_urls": keys})
        self.audit.append(record)
        return pd.DataFrame(rows, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def _hop_openalex(self, seed_key, ident, depth, K, record):
        refs, found = self.oa_refs.get(seed_key), True
        if refs is None:  # seed not admitted from an OpenAlex search: ask for its references
            response = self._get(f"{OA_WORKS}/{ident}", allow_missing=True,
                                 params=self._oa_params(select="referenced_works"))
            found = response.status_code != 404
            refs = [str(r).rsplit("/", 1)[-1] for r in (response.json().get("referenced_works") or [])] if found else []
        ids = list(dict.fromkeys(refs))[:OA_REFERENCE_LIMIT]
        record.update(seed_in_citation_graph=found, references_returned=len(refs),
                      references_truncated=len(refs) > OA_REFERENCE_LIMIT)
        works = []
        # Two documented spellings of the id filter: if the first is rejected (400) or finds
        # nothing for a non-empty list, the second is tried once. The audit records which won.
        for form in ("openalex", "ids.openalex") if ids else ():
            try:
                response = self._get(OA_WORKS, params=self._oa_params(
                    filter=f"{form}:" + "|".join(ids), select=OA_SELECT, **{"per-page": len(ids)}))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400 and form == "openalex":
                    continue
                raise
            by_id = {str(w.get("id", "")).rsplit("/", 1)[-1]: w for w in response.json().get("results") or []}
            works = [by_id[i] for i in ids if i in by_id]  # reference-list order
            record["id_filter"] = form
            if works:
                break
        return self._admit_cited([self._oa_row(w) for w in works], seed_key, depth, K, record)

    def _admit_cited(self, rows, seed_key, depth, K, record):
        keys, accepted, usable = [], 0, 0
        for row in rows:
            if not row:
                continue
            ref_key = normalize_url(row["url"])
            if ref_key == seed_key or ref_key in keys:
                continue
            usable += 1
            if len(keys) >= K:
                continue
            if ref_key not in self.sources:
                if not self._admit_wide(row, depth + 1):
                    continue
                accepted += 1
            keys.append(ref_key)
        record.update(with_abstract=usable, accepted_new=accepted, already_in_pool=len(keys) - accepted)
        return keys

    def _hop_semantic_scholar(self, papers, seed_key, depth, K, record):
        return self._admit_cited([self._s2_row(p) for p in papers], seed_key, depth, K, record)

    def _hop_arxiv(self, papers, seed_aid, depth, K, record):
        order = []
        for paper in papers:
            ref = str((paper.get("externalIds") or {}).get("ArXiv") or "").strip()
            if ARXIV_ID.fullmatch(ref):
                order.append(ref)
            elif len(_norm_title(paper.get("title")).split()) >= 4:
                order.append(paper)  # no arXiv link: a candidate for the title fallback
        matched = self._match_titles([x for x in order if isinstance(x, dict)][:TITLE_LOOKUPS_MAX], record)
        cited, title_rows = [], {}
        for item in order:
            if isinstance(item, dict):
                if id(item) not in matched:
                    continue
                ref, row = matched[id(item)]
                title_rows[ref] = row
            else:
                ref = item
            if ref != seed_aid and ref not in cited:
                cited.append(ref)
        record["arxiv_resolvable"] = len(cited)
        cited = cited[:K]
        new = [ref for ref in cited if f"arxiv.org/abs/{ref}" not in self.sources]
        accepted_new = sum(1 for ref in new if ref in title_rows and self._admit(title_rows[ref], depth + 1))
        by_id = [ref for ref in new if ref not in title_rows]
        if by_id:
            response = self._get("https://export.arxiv.org/api/query",
                                 params={"id_list": ",".join(by_id), "max_results": len(by_id)})
            wanted = set(by_id)
            for row in self._atom_rows(response.content):
                parts, ref = urlsplit(row["url"]), arxiv_id(row["url"])
                # id_list reports unknown ids as entries under /api/errors; skip those.
                if (parts.hostname in {"arxiv.org", "www.arxiv.org"} and parts.path.startswith("/abs/")
                        and ref in wanted and self._admit(row, depth + 1)):
                    wanted.discard(ref)
                    accepted_new += 1
        record.update(requested_new=len(new), accepted_new=accepted_new,
                      already_in_pool=len(cited) - len(new))
        return [f"arxiv.org/abs/{ref}" for ref in cited if f"arxiv.org/abs/{ref}" in self.sources]

    def _match_titles(self, papers, record):
        """{id(paper): (arXiv id, row)} for references found on arXiv by a verified title search."""
        matches = {}
        for start in range(0, len(papers), TITLE_BATCH):
            batch = papers[start:start + TITLE_BATCH]
            query = " OR ".join('ti:"%s"' % " ".join(_norm_title(p["title"]).split()[:12]) for p in batch)
            response = self._get("https://export.arxiv.org/api/query",
                                 params={"search_query": query, "start": 0, "max_results": 5 * len(batch)})
            entries = self._atom_rows(response.content, authors=True)
            for paper in batch:
                want = _norm_title(paper.get("title"))
                first = _surname(((paper.get("authors") or [{}])[0] or {}).get("name", ""))
                year = paper.get("year")
                for entry in entries:
                    parts, ref = urlsplit(entry["url"]), arxiv_id(entry["url"])
                    if not ref or parts.hostname not in {"arxiv.org", "www.arxiv.org"} or not parts.path.startswith("/abs/"):
                        continue
                    if difflib.SequenceMatcher(None, want, _norm_title(entry["title"])).ratio() < TITLE_SIMILARITY_MIN:
                        continue
                    if not first or first not in {_surname(name) for name in entry["authors"]}:
                        continue
                    published = entry["date"][:4]
                    if year and published.isdigit() and abs(int(year) - int(published)) > TITLE_YEARS_MAX_APART:
                        continue
                    matches[id(paper)] = (ref, {k: entry[k] for k in COLUMNS})
                    break
        record.update(title_lookups=len(papers), title_matches=len(matches))
        return matches
