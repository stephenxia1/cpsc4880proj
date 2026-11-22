# OpenAlex probe (no GPU), as a plan for driver.sbatch or a watcher request: checks, with the
# OPENALEX_API_KEY from .env, how the OpenAlex corpus's requests behave from Bouchet. It reports
# counts only (never the key): search results with abstracts, and for three seeds how many cited
# works each id-filter form returns and how many of those carry abstracts. About ten requests.

.venv/bin/python - <<'PY' || log "OpenAlex probe failed"
import time
import httpx
from dotenv import dotenv_values

key = (dotenv_values(".env").get("OPENALEX_API_KEY") or "").strip()
print(f"OPENALEX_API_KEY in .env: {'yes' if key else 'no'}", flush=True)
base = "https://api.openalex.org/works"
def get(params):
    params = {**params, **({"api_key": key} if key else {})}
    response = httpx.get(base, params=params, timeout=40)
    time.sleep(0.5)
    return response
r = get({"search": "forced air cooling battery thermal management", "per-page": 50,
         "filter": "has_abstract:true", "select": "id,doi,referenced_works,locations"})
print(f"search: HTTP {r.status_code}", flush=True)
if r.status_code != 200:
    print(r.text[:200].replace(key, "[KEY]") if key else r.text[:200])
    raise SystemExit(0)
works = r.json()["results"]
print(f"search results: {len(works)}; with references: {sum(1 for w in works if w.get('referenced_works'))}", flush=True)
for w in [w for w in works if w.get("referenced_works")][:3]:
    refs = [x.rsplit("/", 1)[-1] for x in w["referenced_works"]][:100]
    line = [f"seed {w['id'].rsplit('/', 1)[-1]}: {len(refs)} refs"]
    for form in ("openalex", "ids.openalex"):
        rr = get({"filter": f"{form}:" + "|".join(refs), "per-page": 100,
                  "select": "id,abstract_inverted_index,primary_location"})
        res = rr.json().get("results", []) if rr.status_code == 200 else []
        line.append(f"{form}: HTTP {rr.status_code}, {len(res)} found, "
                    f"{sum(1 for x in res if x.get('abstract_inverted_index'))} with abstract")
    print(" | ".join(line), flush=True)
PY
log "openalex probe done"
