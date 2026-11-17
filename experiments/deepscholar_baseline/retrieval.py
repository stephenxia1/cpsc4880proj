"""Audited adapters; one explicit, paced retry for arXiv GET timeouts."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import ipaddress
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


class Retrieval:
    def __init__(self, request, ledger, *, enable_web=False, tavily_key=None, client=None,
                 arxiv_interval=None, clock=time.monotonic, sleep=time.sleep):
        self.request, self.ledger, self.enable_web, self.tavily_key = request, ledger, enable_web, tavily_key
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
        self.clock, self.sleep = clock, sleep
        self.last_arxiv_end = None
        self.request_lock = threading.RLock()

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

    def _admit(self, row):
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
                 allow_missing=False, **kwargs):
        retryable = method == "GET" and urlsplit(url).hostname in {
            "export.arxiv.org", "arxiv.org", "www.arxiv.org"}
        for attempt in range(1, 3 if retryable else 2):
            try:
                return self._request_once(
                    method, url, allow_redirect_response=allow_redirect_response,
                    allow_missing=allow_missing,
                    retry_timeout=retryable and attempt == 1, attempt=attempt, **kwargs)
            except (httpx.ReadTimeout, httpx.ConnectTimeout):
                # _request_once only propagates the first retryable timeout.
                # Hold the shared lock while waiting, preserving provider pacing.
                with self.request_lock:
                    self.sleep(max(3.0, self.arxiv_interval))

    def _request_once(self, method, url, *, allow_redirect_response=False,
                      allow_missing=False, retry_timeout=False, attempt=1, **kwargs):
        host = urlsplit(url).hostname
        provider = "arxiv" if host in {"export.arxiv.org", "arxiv.org", "www.arxiv.org"} else (
            "tavily" if host == "api.tavily.com" else "web_read")
        with self.request_lock:
            self.ledger._check()
            if provider == "arxiv" and self.last_arxiv_end is not None:
                wait = self.arxiv_interval - (self.clock() - self.last_arxiv_end)
                if wait > 0:
                    self.sleep(wait)
            self.ledger.retrieval("tavily_search" if provider == "tavily" else "http_get")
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
            record.update(status=response.status_code, elapsed_seconds=round(self.clock()-started, 3),
                          retry_after_seconds=self._retry_after(response.headers.get("retry-after")))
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
        return self._request(
            "GET", url, allow_redirect_response=allow_redirect_response,
            allow_missing=allow_missing, **kwargs)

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

    def citation_hop(self, seed_url, query, K=50):
        """Expand an admitted seed paper's citation and terminology lineage on arXiv."""
        key = normalize_url(seed_url)
        if key not in self.sources:
            raise GuardError("Citation hop requires an already admitted source")
        frame = self.search("ARXIV", query, K)
        self.audit.append({"operation": "citation_hop", "seed_url": key,
                           "accepted": len(frame)})
        return frame

    def read_fulltext(self, seed_url, candidate_urls=()):
        """Fetch bounded arXiv HTML body sections for an admitted paper with abstract fallback."""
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
        response = self._get(html_url, allow_redirect_response=True, allow_missing=True)
        extracted = ""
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
        if extracted and "[Full-Text Evidence]" not in seed["snippet"]:
            seed["snippet"] = f"{seed['snippet']} [Full-Text Evidence] {extracted}"
        self.audit.append({"operation": "read_fulltext", "seed_url": key,
                           "html_extracted": bool(extracted)})
        ordered_keys = [key]
        for u in candidate_urls:
            ckey = normalize_url(u)
            if ckey in self.sources and ckey not in ordered_keys:
                ordered_keys.append(ckey)
        rows = [self.sources[k] for k in ordered_keys[:10]]
        return pd.DataFrame(rows, columns=COLUMNS).rename(
            columns={"url": "link", "snippet": "abstract", "date": "published"})

    def enrich_source(self, url, note):
        """Attach verified specialist findings to an admitted paper's snippet."""
        key = normalize_url(url)
        clean = " ".join(str(note).split()).replace("{", "(").replace("}", ")")[:600]
        if key in self.sources and clean and clean not in self.sources[key]["snippet"]:
            self.sources[key]["snippet"] = f"{self.sources[key]['snippet']} [Verified Note] {clean}"
