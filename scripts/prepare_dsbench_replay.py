"""Freeze the shared acquisition prefix from saved search+search runs."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import httpx

from experiments.deepscholar_baseline.budget import MatchedLedger, MatchedLimits
from experiments.deepscholar_baseline.integration import Request
from experiments.deepscholar_baseline.retrieval import Retrieval


def freeze(run, cache, limits, *, include_final=False, frozen_prefix=None):
    request = Request.from_dict(json.loads((run / "request.json").read_text()))
    audit = json.loads((run / "profile-metrics.json").read_text())["comparison_audit"]
    actions = [(e["round"], e["slot"], e["query"]) for e in audit if e.get("executed_tool") == "arxiv_search"]
    if [(r, s) for r, s, _ in actions] != [(1, 1), (1, 2), (2, 1), (2, 2)]:
        raise ValueError("Missing complete search+search control")
    http = [e for e in json.loads((run / "retrieval-audit.json").read_text())
            if e.get("provider") == "arxiv" and e.get("response_sha256")]
    if len(http) != 4:
        raise ValueError("Expected four archived search responses")
    with (run / "model-trace.RESTRICTED.jsonl").open() as stream:
        prefix = [json.loads(next(stream)) for _ in range(6)]
    if [e["phase"] for e in prefix] != ["request", "response"] * 3:
        raise ValueError("Cannot identify the saved model prefix")
    def content(i):
        return prefix[i]["body"]["choices"][0]["message"]["content"]
    queries = [q for _, _, q in actions]
    plan = json.loads(content(5))
    if (json.loads(content(1))["queries"] != queries[:2] or plan["first"]["query"] != queries[2]
            or (include_final and plan["second"]["query"] != queries[3])):
        raise ValueError("Search trace and action audit disagree")
    if frozen_prefix is not None and (not include_final or frozen_prefix["queries"] != queries[:3]
                                      or frozen_prefix["request_sha256"] != digest((run / "request.json").read_bytes())):
        raise ValueError("Frozen prefix does not match control")
    records = dict(frozen_prefix["responses"]) if frozen_prefix is not None else {}
    final_refreshed = False
    events = http[3:] if frozen_prefix is not None else (http if include_final else http[:3])
    for event in events:
        key = event["request_sha256"]
        record = json.loads((cache / f"{key}.json").read_text())
        body = base64.b64decode(record["body"], validate=True)
        actual = hashlib.sha256(body).hexdigest()
        if key != record["request_id"] or (actual != event["response_sha256"] and frozen_prefix is None):
            raise ValueError("Archived search response was changed")
        final_refreshed = actual != event["response_sha256"]
        if key in records and records[key] != record["body"]:
            raise ValueError("Final search conflicts with frozen prefix")
        records[key] = record["body"]

    def archived(req):
        # SharedArxiv identifies the request with its query parameters sorted.
        key = request_key(str(req.url.copy_with(query=None)), req.url.params)
        return httpx.Response(200, content=base64.b64decode(records[key], validate=True))

    adapter = Retrieval(request, MatchedLedger(MatchedLimits(**limits)),
                        client=httpx.Client(transport=httpx.MockTransport(archived)))
    replay_queries = queries if include_final else queries[:3]
    for idx, query in enumerate(replay_queries):
        adapter.search("ARXIV", native_query(query) if idx < 2 else query, 50)
    return dict(request=json.loads((run / "request.json").read_text()),
                 request_sha256=digest((run / "request.json").read_bytes()), queries=replay_queries,
                 background=content(3), usage=[prefix[i]["body"]["usage"]
                                               for i in ((1, 3, 5) if include_final else (1, 3))],
                 responses=records,
                 **({"final_search_cache_refreshed": final_refreshed} if frozen_prefix is not None else {}))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request_key(url, params):
    return digest(str(httpx.Request("GET", url, params=sorted(httpx.QueryParams(params).multi_items())).url).encode())


def native_query(query):
    parts = [q.strip() for q in query.split("AND")]
    return " AND ".join("all:" + q for q in parts) if len(parts) > 1 else parts[0]


if __name__ == "__main__":
    runs, cache, release, output = map(Path, sys.argv[1:])
    limits = json.loads(release.read_text())["limits"]
    output.mkdir(mode=0o700, exist_ok=False)
    n = 0
    for run in sorted(runs.iterdir()):
        if run.name == "q06":
            continue
        result = freeze(run, cache, limits)
        with (output / f"{run.name}.json").open("x") as stream:
            json.dump(result, stream)
        n += 1
    print(f"Verified {n} saved acquisition prefixes")
