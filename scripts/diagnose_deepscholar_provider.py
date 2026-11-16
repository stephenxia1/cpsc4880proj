"""One metadata-only provider probe, using an exact previously failed query.

No model, GPU, question construction, retries, response-body printing or
pipeline modification. Run each invocation only under explicit investigation
authorization; a probe is not a research-system rerun.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime, timezone

import httpx
from defusedxml import ElementTree


def failed_query(artifacts, index=0):
    request = json.loads((artifacts / "request.json").read_text())
    if request["example_id"] != "9968f52a0b54b78fa1d43048a1d5a70f":
        raise ValueError("Only the already-approved failed battery case is in scope")
    for line in (artifacts / "model-trace.RESTRICTED.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["phase"] == "response":
            for choice in event["body"].get("choices", []):
                for tool in choice.get("message", {}).get("tool_calls") or []:
                    if tool["function"]["name"] == "search_arxiv":
                        queries = json.loads(tool["function"]["arguments"])["queries"]
                        if not 0 <= index < len(queries):
                            raise ValueError("Query index outside the original failed batch")
                        return queries[index]
    raise ValueError("Missing exact failed query")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--user-agent", default=None)
    parser.add_argument("--query-index", type=int, default=0)
    args = parser.parse_args()
    query = failed_query(args.artifacts, args.query_index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the output before any network call; never silently repeat a probe.
    with args.output.open("x") as file:
        result = {
            "origin": args.origin, "started_at": datetime.now(timezone.utc).isoformat(),
            "original_batch_query_index": args.query_index,
            "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "endpoint": "https://export.arxiv.org/api/query",
            "max_results": 3, "trust_env": False, "follow_redirects": False,
            "explicit_user_agent": args.user_agent, "model_calls": 0,
            "maximum_http_attempts": 1,
        }
        start = time.monotonic()
        try:
            headers = {"User-Agent": args.user_agent} if args.user_agent else None
            with httpx.Client(timeout=30, follow_redirects=False, trust_env=False) as client:
                response = client.get(
                    result["endpoint"], params={"search_query": query, "start": 0, "max_results": 3},
                    headers=headers,
                )
            body = response.content
            result.update(
                status=response.status_code, response_bytes=len(body),
                body_sha256=hashlib.sha256(body).hexdigest(),
                headers={k: response.headers[k] for k in (
                    "server", "date", "retry-after", "content-type", "via",
                    "x-cache", "x-cache-hits", "x-served-by", "x-timer",
                ) if k in response.headers},
                error_page_markers={
                    marker: marker.encode() in body.lower()
                    for marker in ("too many requests", "rate limit", "cloudflare", "captcha",
                                   "access denied", "temporarily unavailable")
                },
            )
            try:
                tree = ElementTree.fromstring(body)
                result["atom_entries"] = len(tree.findall("{http://www.w3.org/2005/Atom}entry"))
                result["xml_root"] = tree.tag
            except Exception as exc:
                result["xml_parse_error_type"] = type(exc).__name__
        except Exception as exc:
            result["network_error_type"] = type(exc).__name__
        finally:
            result["elapsed_seconds"] = round(time.monotonic() - start, 3)
            json.dump(result, file, indent=2)
            file.write("\n")
            file.flush()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
