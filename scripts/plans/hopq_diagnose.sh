# Diagnose the multi-question study's pipeline failures from the runs' own artifacts (no GPU,
# no network). For each failed run, and one completed run on the same question for contrast:
# the queries the agent issued, the pool size, how the native relevance filter answered, and
# for planner failures the workflows the planner named. Prints arXiv titles and the agent's own
# queries only; no abstracts, reports or keys.

.venv/bin/python - <<'PY' || log "diagnosis failed"
import collections, json, re
from pathlib import Path

FILTER = "is the article relevant to the specific interests"
SLUGS = ["av-datasets", "word2vec", "cantonese-asr", "spp-cnn", "lowres-face"]


def last_user(body):
    msgs = body.get("messages") or []
    return " ".join(str(m.get("content", "")) for m in msgs if m.get("role") in ("system", "user"))


def content(body):
    try:
        return body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def diagnose(run):
    out = json.loads((run / "outcome.json").read_text()) if (run / "outcome.json").exists() else {}
    pool_file = run / "comparison-source-pool.RESTRICTED.json"
    pool = json.loads(pool_file.read_text()) if pool_file.exists() else []
    trace = run / "model-trace.RESTRICTED.jsonl"
    rows = [json.loads(l) for l in trace.read_text().splitlines()] if trace.exists() else []
    queries, plans, schemas, answers, finish = [], [], set(), collections.Counter(), collections.Counter()
    in_filter, pending = False, []
    for r in rows:
        body = r.get("body") or {}
        if r.get("phase") == "request":
            text = last_user(body)
            kind = ("filter" if FILTER in text else "planner" if "Delegate at most" in text
                    else "query" if "Return exactly one distinct arXiv search query" in text
                    else "router" if "Choose one candidate paper" in text else "other")
            in_filter = in_filter or kind == "filter"
            pending.append(kind)
            rf = body.get("response_format")
            if kind in ("planner", "router") and rf:
                schemas.add(json.dumps(rf, sort_keys=True)[:600])
        else:
            kind = "filter" if in_filter else (pending.pop(0) if pending else "other")
            text = content(body)
            finish[body.get("choices", [{}])[0].get("finish_reason")] += 1
            if kind == "filter":
                first = re.sub(r"[^a-z]", "", text.strip().split()[0].lower()) if text.strip() else "<empty>"
                answers[first if first in ("true", "false") else f"other:{text.strip()[:40]!r}"] += 1
            elif kind == "query":
                try:
                    queries.append(json.loads(text)["queries"][0])
                except Exception:
                    queries.append(f"<unparsed {len(text)} chars>")
            elif kind == "planner":
                try:
                    plans.append([(t.get("workflow"), len(t.get("objective", ""))) for t in json.loads(text)["tasks"]])
                except Exception:
                    plans.append(f"<unparsed {len(text)} chars>")
    print(f"  {run.name}: {out.get('status')} | {str(out.get('error'))[:70]}")
    print(f"    pool {len(pool)} | queries {queries}")
    if plans:
        print(f"    planner (workflow, objective chars): {plans}")
    if answers:
        print(f"    filter answers: {dict(answers.most_common(6))}")
    print(f"    finish reasons: {dict(finish)}")
    for t in [p.get("title", "")[:90] for p in pool[:6]]:
        print(f"      - {t}")
    return schemas


schemas = set()
for slug in SLUGS:
    root = Path(f"results/matched-300k-hopq-{slug}-v1")
    runs = sorted(p for p in root.glob("*-a*") if p.is_dir() and not p.name.endswith("-export"))
    print(f"\n== {slug}: {len(runs)} run directories")
    failed = [r for r in runs if '"failed"' in (r / "outcome.json").read_text()] if runs else []
    done = [r for r in runs if (r / "outcome.json").exists() and '"completed"' in (r / "outcome.json").read_text()]
    for run in failed + done[:1]:
        schemas |= diagnose(run)
print("\n== planner/router response_format as sent to vLLM (first 600 chars each)")
for s in sorted(schemas):
    print("  ", s)
PY
log "hopq diagnosis done"
