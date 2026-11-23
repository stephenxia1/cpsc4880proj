"""OpenAlex arXiv-share probe (question text only; no rubric): share of the references of the
top 5 relevant works (with >= 10 references) that have an arXiv version."""
import json, sys, time
import httpx

ARXIV_SOURCE = "https://openalex.org/S4306400194"
client = httpx.Client(timeout=60, headers={"User-Agent": "research-probe/0.1"})

def get(params, path="works", tries=6):
    for t in range(tries):
        r = client.get(f"https://api.openalex.org/{path}", params=params)
        if r.status_code == 200:
            time.sleep(0.3); return r.json()
        time.sleep(5 * (t + 1))
    raise RuntimeError(f"OpenAlex {r.status_code}")

def on_arxiv(w):
    if (w.get("doi") or "").lower().startswith("https://doi.org/10.48550"): return True
    for loc in w.get("locations") or []:
        if ((loc.get("source") or {}).get("id") == ARXIV_SOURCE) or "arxiv.org" in (loc.get("landing_page_url") or ""):
            return True
    return False

def probe(query):
    top = get({"search": query, "filter": "referenced_works_count:>9", "per-page": 5,
               "select": "id,title,publication_year,referenced_works"})["results"]
    refs = [r for w in top for r in w["referenced_works"]]
    uniq = list(dict.fromkeys(refs)); hits = 0
    for i in range(0, len(uniq), 50):
        batch = [u.rsplit("/", 1)[1] for u in uniq[i:i + 50]]
        res = get({"filter": "openalex:" + "|".join(batch), "per-page": 50, "select": "id,doi,locations"})["results"]
        hits += sum(on_arxiv(w) for w in res)
    return {"top": [(w["title"] or "")[:80] for w in top], "refs": len(uniq), "arxiv_refs": hits,
            "share": round(hits / len(uniq), 3) if uniq else None}

if __name__ == "__main__":
    cands = json.load(open(sys.argv[1])); out = {}
    for c in cands:
        out[c["id"]] = probe(c["query"])
        print(f'{c["id"]:24s} share {out[c["id"]]["share"]} refs {out[c["id"]]["refs"]:4d} | {c["query"][:70]}', flush=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
