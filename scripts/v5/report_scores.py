"""Report a v5 rescoring job: per-metric means beside the original suite scores.

  report_scores.py <name> <score folder> <judge tag: llama|mistral> [<judge log> ...]

Copies the score folder's summary.json, a digest of its judge-validation records and of its
failed OpenAlex lookups to $V5_OUT/<name>/, and a filtered copy of each judge log. Originals:
the teammate's v5 and v4 suite scores for the same judge (v5's nugget cells are the broken 0s
being repaired; its document-importance cells mostly failed).
"""
import collections
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redact import Out, redact  # noqa: E402

sys.stdout = Out(sys.stdout)
OUT = Path(os.environ["V5_OUT"])
TM_S = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2")
ORIGINAL = {"facet_mot_v5": TM_S / "qwen35-facet-mot-v5", "facet_mot_v4": TM_S / "qwen35-facet-mot-v4"}
name, score, tag, logs = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
dest = OUT / name
dest.mkdir(parents=True, exist_ok=True)


def say(*a):
    print(*a, flush=True)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x):
    return "None" if x is None else f"{x:.4f}"


summary_path = score / "summary.json"
if not summary_path.is_file():
    say(f"{name}: no summary.json in {score}")
else:
    summary = json.loads(summary_path.read_text())
    (dest / "summary.json").write_text(redact(json.dumps(summary, indent=1)) + "\n")
    say(f"{name}: {summary.get('model')} status {summary.get('status')} count {summary.get('count')}")
    for arm, a in summary.get("arms", {}).items():
        orig_file = ORIGINAL.get(arm, Path("/nonexistent")) / f"dsbench_63/score-{tag}/summary.json"
        orig = json.loads(orig_file.read_text())["arms"][arm]["per_question"] if orig_file.is_file() else {}
        say(f"  {arm}: n_parsed {a.get('n_parsed')} (original summary {'found' if orig else 'missing'})")
        for metric in a.get("metric_counts", {}):
            new = {q: v[metric] for q, v in a.get("per_question", {}).items() if metric in v}
            old = {q: v[metric] for q, v in orig.items() if metric in v}
            nv = {q: c["value"] for q, c in new.items() if c["status"] == "completed"}
            ov = {q: c["value"] for q, c in old.items() if c.get("status") == "completed"}
            both = sorted(nv.keys() & ov.keys(), key=int)
            errors = collections.Counter(c.get("error_type") for c in new.values() if c["status"] == "failed")
            diffs = [abs(nv[q] - ov[q]) for q in both]
            say(f"    {metric:24s} new: {len(nv):2d} done, mean {fmt(mean(list(nv.values())))}, failed {dict(errors)}"
                f" | original: {len(ov):2d} done, mean {fmt(mean(list(ov.values())))}"
                f" | on {len(both)} common cells: new {fmt(mean([nv[q] for q in both]))}"
                f" vs original {fmt(mean([ov[q] for q in both]))}, equal {sum(d == 0 for d in diffs)},"
                f" max |diff| {fmt(max(diffs) if diffs else None)}")

val = score / "judge-validation.jsonl"
if val.is_file():
    counts = collections.Counter()
    for line in val.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        counts[(r.get("arm"), r.get("metric"), r.get("status"), r.get("attempt"))] += 1
    digest = [{"arm": k[0], "metric": k[1], "status": k[2], "attempt": k[3], "n": n}
              for k, n in sorted(counts.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]
    (dest / "judge-validation-digest.json").write_text(json.dumps(digest, indent=1) + "\n")
    invalid = sum(d["n"] for d in digest if d["status"] == "invalid")
    say(f"  judge validation: {sum(d['n'] for d in digest)} records, {invalid} invalid (retried)")

fail = Path(str(score) + ".openalex-failures.jsonl")
if fail.is_file():
    rows = [json.loads(line) for line in fail.read_text().splitlines() if line.strip()]
    errs = collections.Counter(str(r.get("error"))[:80] for r in rows)
    digest = {"failed_lookups": len(rows), "distinct_urls": len({r["url"] for r in rows}), "errors": errs.most_common(10)}
    (dest / "openalex-failures-digest.json").write_text(redact(json.dumps(digest, indent=1)) + "\n")
    say(f"  failed OpenAlex lookups: {json.dumps(digest)}")
else:
    say("  failed OpenAlex lookups: none (no failures file)")

NOISE = re.compile(r"Getting parser|it/s\]|s/it\]|^curl: \(7\)|^\s*$|Provider List|warnings.warn|UserWarning")
for log in logs:
    p = Path(log)
    if not p.is_file():
        continue
    lines = [l for l in p.read_text(errors="replace").replace("\r", "\n").splitlines() if not NOISE.search(l)]
    lines = [l[:400] for l in lines if not l.startswith((" ", "{", "}", "'", '"'))] if "vllm" not in p.name else lines
    keep = lines[:60] + ["... (trimmed) ..."] + lines[-120:] if len(lines) > 200 else lines
    (dest / (p.name + ".filtered")).write_text(redact("\n".join(keep)) + "\n")
    say(f"  log {p.name}: {len(lines)} lines kept (filtered copy saved)")
