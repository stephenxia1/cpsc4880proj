import json
import subprocess
import sys

import httpx
import pytest

from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.provider_preflight import probe, validate
from experiments.deepscholar_baseline.retrieval import Retrieval
from experiments.deepscholar_baseline.shared_arxiv import CooldownActive, SharedArxiv
from .test_guards import atom

URL = "https://export.arxiv.org/api/query"


def test_cross_process_cache_deduplicates_identical_requests(tmp_path):
    script = """
import sys, time
from pathlib import Path
import httpx
from experiments.deepscholar_baseline.shared_arxiv import SharedArxiv
p=Path(sys.argv[1])
def dispatch():
    with (p/'physical.txt').open('a') as f: f.write('request\\n')
    time.sleep(.1)
    return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
r,m=SharedArxiv(p,interval=.1).request('https://export.arxiv.org/api/query',{'search_query':'fixture'},dispatch)
assert r.status_code==200
"""
    processes = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path)]) for _ in range(2)]
    assert [p.wait(timeout=15) for p in processes] == [0, 0]
    assert (tmp_path / "physical.txt").read_text().splitlines() == ["request"]


def test_cached_responses_preserve_logical_budget_and_reapply_policy(tmp_path):
    calls = []
    def transport(request):
        calls.append(request)
        return httpx.Response(200, content=atom([{
            "id": "http://arxiv.org/abs/2001.00001", "title": "Fixture",
            "summary": "Original provider evidence.", "published": "2020-01-01",
        }]))
    adapters = [
        Retrieval(Request("fixture", "researchqa", "OPAQUE",
                          blocked_urls=("https://arxiv.org/abs/2001.00001",) if i else ()),
                  MatchedLedger(MatchedLimits()),
                  client=httpx.Client(transport=httpx.MockTransport(transport)),
                  shared_state_dir=tmp_path)
        for i in range(2)
    ]
    assert len(adapters[0].search("ARXIV", "fixture", 50)) == 1
    assert adapters[1].search("ARXIV", "fixture", 50).empty
    assert [a.ledger.acquisition_queries for a in adapters] == [1, 1]
    assert [a.ledger.retrieval_calls for a in adapters] == [1, 0]
    assert len(calls) == 1
    assert adapters[1].audit[0]["operation"] == "response_cache_hit"


def test_pacing_cooldown_and_success_cache_are_shared(tmp_path):
    now, waits = [0.0], []
    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds
    first = SharedArxiv(tmp_path, clock=lambda: now[0], sleep=sleep)
    second = SharedArxiv(tmp_path, clock=lambda: now[0], sleep=sleep)
    dispatch = lambda: httpx.Response(200, content=atom([]))
    first.request(URL, {"search_query": "a"}, dispatch)
    second.request(URL, {"search_query": "b"},
                   lambda: httpx.Response(429, headers={"Retry-After": "120"}))
    assert waits == [5]
    _, metadata = second.request(URL, {"search_query": "a"},
                                 lambda: pytest.fail("Cache hit must not dispatch"))
    assert metadata["cache_hit"]
    with pytest.raises(CooldownActive):
        first.request(URL, {"search_query": "c"}, lambda: pytest.fail("Cooldown must block"))
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_stale_or_corrupt_cache_is_not_replayed(tmp_path):
    now = [0.0]
    transport = SharedArxiv(tmp_path, interval=0, ttl=10, clock=lambda: now[0])
    transport.request(URL, {}, lambda: httpx.Response(200, content=atom([])))
    now[0] = 11
    _, metadata = transport.request(URL, {}, lambda: httpx.Response(200, content=atom([])))
    assert not metadata["cache_hit"]
    cache = next(p for p in tmp_path.glob("*.json") if p.name != "state.json")
    data = json.loads(cache.read_text())
    data["body_sha256"] = "corrupted"
    cache.write_text(json.dumps(data))
    _, metadata = transport.request(URL, {}, lambda: httpx.Response(200, content=atom([])))
    assert not metadata["cache_hit"]


def test_cache_only_preflight_has_explicit_accounting(tmp_path):
    request, limits = Request("fixture", "researchqa", "OPAQUE"), MatchedLimits()
    def transport(request):
        return httpx.Response(200, content=atom([]))
    for i in range(2):
        state = probe(request, limits, "fixture", tmp_path / f"probe-{i}.json",
                      bundle_digest="fixture-release", shared_state_dir=tmp_path / "shared",
                      client=httpx.Client(transport=httpx.MockTransport(transport)))
        validate(state, limits, "fixture-release")
        assert state["resources"]["retrieval_calls"] == (1 if i == 0 else 0)
        assert state["access_mode"] == ("network" if i == 0 else "cache")
        assert state["live_availability_verified"] == (i == 0)
