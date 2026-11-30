"""Network-only probes: DNS, TCP, TLS, and direct HTTPS; no model or benchmark run."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request


def probe(url):
    """Check connection phases separately without disabling TLS verification or using proxies."""
    host = urllib.parse.urlsplit(url).hostname
    result = {"host": host, "url": url, "phases": []}
    addresses = []
    started = time.monotonic()
    try:
        addresses = list(dict.fromkeys(
            row[4][0] for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ))
        result["phases"].append({"phase": "dns", "addresses": addresses,
                                 "seconds": round(time.monotonic() - started, 3)})
    except OSError as exc:
        result["phases"].append({"phase": "dns", "error": type(exc).__name__})
    context = ssl.create_default_context()
    for address in addresses[:2]:
        for phase in ("tcp", "tls"):
            started = time.monotonic()
            item = {"phase": phase, "address": address}
            try:
                with socket.create_connection((address, 443), timeout=5) as connection:
                    if phase == "tls":
                        with context.wrap_socket(connection, server_hostname=host) as secured:
                            item["tls_version"] = secured.version()
                    item["status"] = "ok"
            except (OSError, ssl.SSLError) as exc:
                item["error"] = type(exc).__name__
            item["seconds"] = round(time.monotonic() - started, 3)
            result["phases"].append(item)
    started = time.monotonic()
    item = {"phase": "https"}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=20) as response:
            content = response.read(256000)
            item.update(status=response.status, bytes_read=len(content),
                        content_type=response.headers.get("content-type"),
                        server=response.headers.get("server"),
                        retry_after=response.headers.get("retry-after"))
    except urllib.error.HTTPError as exc:
        item.update(status=exc.code, retry_after=exc.headers.get("retry-after"))
    except (OSError, urllib.error.URLError) as exc:
        item.update(error=type(exc).__name__, reason=str(getattr(exc, "reason", exc))[:200])
    item["seconds"] = round(time.monotonic() - started, 3)
    result["phases"].append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--transport-check", action="store_true")
    args = parser.parse_args()
    if args.transport_check:
        from experiments.deepscholar_baseline.budget import MatchedLimits
        from experiments.deepscholar_baseline.integration import Request
        from experiments.deepscholar_baseline.provider_preflight import probe as provider_probe, validate
        root = Path(__file__).resolve().parents[1]
        released = root / "releases/matched-300k-v3-mot"
        request = Request.from_dict(json.loads((released / "request.json").read_text()))
        query = json.loads((released / "probe-query.json").read_text())["query"]
        states = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for index in range(2):
            state = provider_probe(
                request, MatchedLimits(), query,
                args.output.with_name(args.output.stem + f"-{index}.json"),
                bundle_digest="network-only-transport-diagnostic",
            )
            validate(state, MatchedLimits(), "network-only-transport-diagnostic")
            states.append({
                "access_mode": state["access_mode"], "physical_requests": state["resources"]["retrieval_calls"],
                "model_calls": state["resources"]["model_calls"], "admitted_count": state["admitted_count"],
                "cache_hits": [e for e in state["audit"] if e.get("operation") == "response_cache_hit"],
            })
        assert states[1]["access_mode"] == "cache" and states[1]["physical_requests"] == 0
        assert states[0]["admitted_count"] == states[1]["admitted_count"]
        result = {"label": args.label, "hostname": socket.gethostname(), "checks": states}
        with args.output.open("x") as target:
            json.dump(result, target, indent=2)
        print(json.dumps(result), flush=True)
        return
    query = urllib.parse.urlencode({
        "search_query": "forced-air cooling for battery thermal management",
        "start": 0, "max_results": 50,
    })
    urls = [
        "https://example.com/",
        "https://api.openalex.org/works/W4409893486?select=id",
        "https://export.arxiv.org/api/query?" + query,
        "https://arxiv.org/html/2503.10244v1",
    ]
    state = {"label": args.label, "hostname": socket.gethostname(),
             "started_at": datetime.now(timezone.utc).isoformat(), "model_calls": 0, "probes": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as target:
        for url in urls:
            record = probe(url)
            state["probes"].append(record)
            print(json.dumps(record), flush=True)
            time.sleep(5)
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        json.dump(state, target, indent=2)


if __name__ == "__main__":
    main()
