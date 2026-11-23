# arXiv API probe (no GPU), as a plan for driver.sbatch or a watcher request: how export.arxiv.org
# answers from Bouchet right now. Sends paced searches (one every 5 s, then a slower round) and
# reports each status, the Retry-After header and the start of any non-200 body. About 20 requests
# over about six minutes; it never retries faster than arXiv's three-second guideline.

.venv/bin/python - <<'PY' || log "arXiv probe failed"
import time
import httpx

client = httpx.Client(timeout=40, headers={"User-Agent": "cpsc4880-deepscholar-harness/0.1"})
def probe(label, query):
    t = time.strftime("%H:%M:%S")
    try:
        r = client.get("https://export.arxiv.org/api/query", params={"search_query": query, "max_results": 5})
        extra = "" if r.status_code == 200 else " | " + " ".join(r.text[:160].split())
        print(f"{t} {label}: HTTP {r.status_code} retry-after={r.headers.get('retry-after')}{extra}", flush=True)
        return r.status_code
    except httpx.HTTPError as exc:
        print(f"{t} {label}: {type(exc).__name__}", flush=True)
        return None

codes = []
for i in range(12):
    codes.append(probe(f"fast {i + 1}", f"all:sentiment AND all:generation{' AND all:control' if i % 2 else ''}"))
    time.sleep(5)
print("waiting 120 s", flush=True); time.sleep(120)
for i in range(6):
    codes.append(probe(f"slow {i + 1}", "all:spatial AND all:pyramid AND all:pooling"))
    time.sleep(20)
print("summary:", {c: codes.count(c) for c in set(codes)}, flush=True)
PY
log "arxiv probe done"
