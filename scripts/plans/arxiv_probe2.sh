# arXiv API probe, second form (no GPU): one request every 30 s for about ten minutes, alternating
# a keyword search with an id_list lookup, logging status, latency and the serving cache node, to
# tell a sustained arXiv-side capacity limit ("Rate exceeded.") from intermittent throttling.

.venv/bin/python - <<'PY' || log "arXiv probe 2 failed"
import time
import httpx

client = httpx.Client(timeout=45)
urls = {"search": ("https://export.arxiv.org/api/query", {"search_query": "all:neural AND all:codec", "max_results": 50}),
        "id_list": ("https://export.arxiv.org/api/query", {"id_list": "2210.13438"})}
codes = {}
for i in range(20):
    kind = "search" if i % 2 == 0 else "id_list"
    url, params = urls[kind]
    start = time.monotonic()
    try:
        r = client.get(url, params=params)
        status, body = r.status_code, " ".join(r.text[:40].split()) if r.status_code != 200 else ""
        node = r.headers.get("x-served-by", "").split(",")[-1].strip()
    except httpx.HTTPError as exc:
        status, body, node = type(exc).__name__, "", ""
    codes[(kind, status)] = codes.get((kind, status), 0) + 1
    print(f"{time.strftime('%H:%M:%S')} {kind:7s} {status} {time.monotonic() - start:5.1f}s {node} {body}", flush=True)
    time.sleep(30)
print("summary:", {f"{k}/{s}": n for (k, s), n in sorted(codes.items(), key=str)}, flush=True)
PY
log "arxiv probe 2 done"
