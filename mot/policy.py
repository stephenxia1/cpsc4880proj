"""Per-task restrictions on what the tools may return or open."""

import re
from dataclasses import dataclass, field
from typing import FrozenSet, Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit

_TRACKING_PARAMS = re.compile(r"^(utm_|fbclid$|gclid$|ref$|ref_src$)")
_ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})")


def arxiv_id(url: str) -> Optional[str]:
    """The version-free arXiv id in an abs, pdf or html URL, if there is one."""
    match = _ARXIV_ID.search(url or "")
    return match.group(1) if match else None


def normalize_url(url: str) -> str:
    """Canonical form used for blocking: no scheme, no www, no fragment or tracking params.

    arXiv abs, pdf and html links (any version) all map to arxiv.org/abs/<id>.
    """
    url = (url or "").strip()
    if not url:
        return ""
    if "://" not in url:
        url = "http://" + url
    if aid := arxiv_id(url):
        return f"arxiv.org/abs/{aid}"
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    query = urlencode(
        [(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING_PARAMS.match(k)]
    )
    return host + path + (f"?{query}" if query else "")


def _host(normalized: str) -> str:
    return normalized.split("/", 1)[0].split("?", 1)[0]


def normalize_title(title: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (title or "").lower()).split())


@dataclass(frozen=True)
class ToolPolicy:
    """What one query's tools may touch.

    blocked: normalized URLs (or URL prefixes) that searches drop and browsing refuses.
    blocked_titles: normalized titles; search results with that title are dropped.
        DeepResearch Bench II blocks each task's source article with both.
    allowed_hosts: if set, browsing is limited to these hosts (DeepScholar-Bench: arxiv.org).
    date_cutoff: ISO date; paper search drops anything published on or after it, and
        browsing refuses arXiv ids from a later month (DeepScholar-Bench: the query paper's
        publication date).
    """

    blocked: FrozenSet[str] = field(default_factory=frozenset)
    blocked_titles: FrozenSet[str] = field(default_factory=frozenset)
    allowed_hosts: Optional[FrozenSet[str]] = None
    date_cutoff: Optional[str] = None

    @classmethod
    def build(
        cls,
        blocked_urls: Iterable[str] = (),
        blocked_titles: Iterable[str] = (),
        allowed_hosts: Optional[Iterable[str]] = None,
        date_cutoff: Optional[str] = None,
    ) -> "ToolPolicy":
        blocked = frozenset(u for u in (normalize_url(x) for x in blocked_urls) if u)
        titles = frozenset(t for t in (normalize_title(x) for x in blocked_titles) if len(t) > 10)
        hosts = frozenset(h.lower() for h in allowed_hosts) if allowed_hosts else None
        return cls(blocked=blocked, blocked_titles=titles, allowed_hosts=hosts, date_cutoff=date_cutoff)

    def is_blocked(self, url: str, title: str = "") -> bool:
        # Containment, not equality: pages and search results often append a site or
        # journal name ("<title> | Journal"), and a DOI or short link that redirects to the
        # blocked article is only recognizable by the title of the page it lands on.
        if self.blocked_titles and title:
            candidate = normalize_title(title)
            if any(blocked in candidate for blocked in self.blocked_titles):
                return True
        candidate = normalize_url(url)
        if not candidate:
            return False
        for blocked in self.blocked:
            if candidate == blocked or candidate.startswith((blocked + "/", blocked + "?")):
                return True
        return False

    def _after_cutoff(self, url: str) -> bool:
        """True for new-style arXiv ids (YYMM.NNNNN) from a month after the cutoff's."""
        aid = arxiv_id(url)
        if not (self.date_cutoff and aid and re.match(r"^\d{4}\.", aid)):
            return False
        return aid[:4] > self.date_cutoff[2:4] + self.date_cutoff[5:7]

    def may_browse(self, url: str) -> bool:
        if self.is_blocked(url) or self._after_cutoff(url):
            return False
        if self.allowed_hosts is None:
            return True
        host = _host(normalize_url(url))
        return any(host == h or host.endswith("." + h) for h in self.allowed_hosts)


OPEN = ToolPolicy()
