# Watcher maintenance (no GPU), as a plan for scripts/slurm/driver.sbatch or a watcher request.
# 1. Keeps only the oldest running cpsc4880-watcher job and cancels the others. If a newer
#    watcher picks up this request it cancels itself, and the oldest one then completes it.
# 2. Reports how the external providers answer from Bouchet (HTTP status codes only; the
#    Semantic Scholar key from .env is used for the keyed probes and never printed).

me="${USER:-$(id -un)}"
watchers=$(squeue -h -u "$me" -n cpsc4880-watcher -t RUNNING -o %i 2>/dev/null | sort -n || true)
oldest=$(echo "$watchers" | head -n 1)
log "running watchers: $(echo $watchers); keeping ${oldest:-none}"
for job in $watchers; do
  if [ "$job" != "$oldest" ]; then
    log "cancelling duplicate watcher $job"
    scancel "$job" || log "could not cancel $job"
  fi
done

.venv/bin/python - <<'PY' || log "provider probe failed"
import time
import httpx
from dotenv import dotenv_values

key = (dotenv_values(".env").get("S2_API_KEY") or "").strip()
s2 = "https://api.semanticscholar.org/graph/v1/paper/"
probes = [
    ("arXiv search", "https://export.arxiv.org/api/query",
     {"search_query": "all:neuron AND all:ablation", "max_results": 5}, False),
    ("S2 references", s2 + "arXiv:1706.03762/references", {"fields": "externalIds", "limit": 5}, True),
    ("S2 relevance search", s2 + "search",
     {"query": "neuron ablation interpretability", "limit": 20, "fields": "title,abstract,externalIds"}, True),
    ("S2 bulk search", s2 + "search/bulk", {"query": "neuron ablation interpretability", "fields": "title"}, True),
]
for label, url, params, s2_endpoint in probes:
    for keyed in ([False, True] if s2_endpoint else [False]):
        if keyed and not key:
            print(f"{label} (keyed): no S2_API_KEY in .env", flush=True)
            continue
        codes = []
        for _ in range(3):
            try:
                r = httpx.get(url, params=params, headers={"x-api-key": key} if keyed else {}, timeout=30)
                codes.append(str(r.status_code))
            except httpx.HTTPError as exc:
                codes.append(type(exc).__name__)
            time.sleep(4)
        print(f"{label} ({'keyed' if keyed else 'unkeyed'}): {' '.join(codes)}", flush=True)
PY
log "maintenance done"
