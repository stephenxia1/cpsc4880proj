"""Collect the summary-retained (v5) run's code, logs and summaries into the repository.

Read-only on the teammate's side; writes only under $V5_OUT (a cluster/runs/<request>/ folder,
which the watcher commits). Every copied text passes through redact.py.
  1. v5 code: every file in the v5 checkout that differs from commit 2816e7b ($V5_HET_TREE, an
     extracted copy), copied, plus a unified diff; the same diff for the v4 suite's frozen code.
  2. v5 logs: generation and gate logs, the JSON summaries the two judges printed, and the head
     of each vLLM log.
  3. Suites: candidate suite roots (paths named in the checkouts and logs, plus likely names),
     and for each one found, its release.json, submission.jsonl and every phase's
     stage-summary.json and score-*/summary.json; also OpenAlex scorer caches (size, rows).
"""
import difflib
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redact import Out, redact  # noqa: E402

sys.stdout = Out(sys.stdout)
sys.stderr = Out(sys.stderr)
OUT = Path(os.environ["V5_OUT"])
HET = Path(os.environ["V5_HET_TREE"])
TM_S = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2")
TM_P = Path("/nfs/roberts/project/cpsc4880/cpsc4880_hyx2")
V5_ROOT = TM_S / "cpsc4880proj-mot-het"
V5_JOBS = ("35444648", "35444649", "35444650", "35444651", "35444652")
SKIP_DIRS = {".venv", "logs", "__pycache__", ".pytest_cache", ".cache", "results", "releases",
             "third_party", ".git", "node_modules", ".bootstrap", "quality", "reports"}
TEXT_SUFFIX = {".py", ".sh", ".sbatch", ".yaml", ".yml", ".json", ".toml", ".txt", ".md", ".in", ".lock", ".cfg", ".ini"}


def say(*a):
    print(*a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mtime(p):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.stat(p).st_mtime))


def write(rel, text):
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(redact(text))


def files_under(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix in TEXT_SUFFIX:
                out[str(p.relative_to(root))] = p
    return out


def diff_tree(root, label, copy):
    mine, base = files_under(root), files_under(HET)
    changed = []
    patch = []
    for rel in sorted(set(mine) | set(base)):
        a, b = base.get(rel), mine.get(rel)
        if a and b and sha(a) == sha(b):
            continue
        status = "new" if not a else ("deleted" if not b else "modified")
        changed.append({"path": rel, "status": status, **({"mtime": mtime(b), "sha256": sha(b)} if b else {})})
        if status == "deleted":
            continue  # absent from this copy (slim checkouts); listed, not diffed
        old = a.read_text(errors="replace").splitlines(keepends=True) if a else []
        new = b.read_text(errors="replace").splitlines(keepends=True) if b else []
        patch.extend(difflib.unified_diff(old, new, f"2816e7b/{rel}", f"{label}/{rel}"))
        if copy and b:
            write(f"{label}/files/{rel}", b.read_text(errors="replace"))
    write(f"{label}/changed-vs-2816e7b.json", json.dumps(changed, indent=1) + "\n")
    write(f"{label}/vs-2816e7b.diff", "".join(patch))
    say(f"{label}: {root}: {len(changed)} files differ from 2816e7b")
    for c in changed:
        if c["status"] != "deleted":
            say(f"  {c['status']:8s} {c['path']} {c.get('mtime', '')}")
    say(f"  ({sum(c['status'] == 'deleted' for c in changed)} files of 2816e7b absent from this copy)")


def last_json(text):
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l == "{"]
    dec = json.JSONDecoder()
    for i in reversed(starts):
        chunk = "\n".join(lines[i:])
        try:
            obj, _ = dec.raw_decode(chunk)
            return obj
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------- 1. code
say("===== 1. code =====")
diff_tree(V5_ROOT, "v5-code", copy=True)
v4 = TM_S / "qwen35-facet-mot-v4/code"
if v4.is_dir():
    diff_tree(v4, "v4-code", copy=False)
for root in (TM_P / "cpsc4880proj-mot-het",):
    if root.is_dir():
        diff_tree(root, "project-checkout-code", copy=False)

# ---------------------------------------------------------------- 2. logs
say("\n===== 2. v5 logs =====")
logs = V5_ROOT / "logs"
paths_seen = set()
for f in sorted(logs.glob("*.log")) if os.access(logs, os.R_OK) else []:
    if not any(j in f.name for j in V5_JOBS):
        continue
    text = f.read_text(errors="replace")
    paths_seen.update(re.findall(r"/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/[A-Za-z0-9._-]+", text))
    if "-vllm-" in f.name:
        write(f"v5-logs/{f.name}.head", "\n".join(text.splitlines()[:60]) + "\n")
    elif "judge" in f.name:
        summary = last_json(text)
        if summary is not None:
            write(f"v5-logs/{f.stem}.summary.json", json.dumps(summary, indent=1) + "\n")
        other = [l for l in text.splitlines() if not l.startswith((" ", "{", "}", "'", "\"")) and len(l) < 400]
        write(f"v5-logs/{f.name}.lines", "\n".join(other[:80] + ["..."] + other[-60:]) + "\n")
        say(f"  {f.name}: summary {'saved' if summary else 'not found'}; {len(text.splitlines())} lines")
    else:
        lines = text.replace("\r", "\n").splitlines()
        if len(text) > 400_000:
            keep = [l for l in lines if re.search(r"Running|FAILED|Reused|manifest|Error|error|Traceback", l)]
            lines = lines[:200] + ["... (trimmed) ..."] + keep[:400] + ["... (tail) ..."] + lines[-200:]
        write(f"v5-logs/{f.name}", "\n".join(lines) + "\n")
        say(f"  {f.name}: copied ({len(lines)} lines)")

# ---------------------------------------------------------------- 3. suites
say("\n===== 3. suites =====")
for root in (V5_ROOT, TM_P / "cpsc4880proj-mot-het"):
    for rel, p in files_under(root).items():
        try:
            paths_seen.update(re.findall(r"/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/[A-Za-z0-9._-]+",
                                         p.read_text(errors="replace")))
        except OSError:
            pass
guesses = ["qwen35-facet-mot-v5", "qwen35-facet-mot-v5-dsbench", "qwen35-facet-mot-v5-1m", "qwen35-facet-v5",
           "qwen35-facet-mot-v5-researchqa", "qwen35-facet-mot-v5-rqa", "qwen35-facet-mot-bg-v1",
           "qwen35-facet-mot-v4-bg", "qwen35-facet-mot-neutral-v1", "qwen35-facet-mot-v5-neutral",
           "qwen35-facet-mot-v4-no-outline", "qwen35-facet-mot-v4-nooutline", "qwen35-researchqa-test-100",
           "qwen35-facet-mot-v1", "qwen35-facet-mot-v2", "qwen35-facet-mot-v3", "qwen35-facet-mot-v4",
           "qwen35-facet-mot-outline-v1", "qwen35-simple-v1", "qwen35-baselines-1m-v8-dsbench",
           "qwen35-forced-ablation-v1", "qwen35-forced-ablation-v1/nugget-repair",
           "qwen35-forced-ablation-v1/hop-importance-repair-v2", "qwen35-baselines-1m-v1"]
cands = sorted({Path(p) for p in paths_seen} | {TM_S / g for g in guesses})
say("path names found in the v5 checkouts and logs: " + ", ".join(sorted({Path(p).name for p in paths_seen})))
PHASES = ("dsbench_63", "researchqa_test_100", "researchqa_dev_50", "researchqa_smoke_2")
found = {}
for c in cands:
    try:
        ok = c.is_dir()
    except OSError:
        ok = False
    if not ok:
        continue
    listable = os.access(c, os.R_OK)
    rel_name = str(c.relative_to(TM_S))
    has_release = (c / "release.json").is_file()
    say(f"\n{c}: exists, listable={listable}, release.json={has_release}")
    if listable:
        try:
            say("  contains: " + str(sorted(e.name for e in os.scandir(c))[:60]))
        except OSError:
            pass
    if not has_release:
        continue
    found[rel_name] = c
    rel = json.loads((c / "release.json").read_text())
    slim = {k: v for k, v in rel.items() if k != "artifact_sha256"}
    slim["artifact_count"] = len(rel.get("artifact_sha256", {}))
    write(f"suites/{rel_name}/release.json", json.dumps(slim, indent=1) + "\n")
    say(f"  arch {rel.get('architecture')}; phases {[p.get('name') for p in rel.get('phases', [])]}; "
        f"output_root {rel.get('output_root')}")
    for name in ("submission.jsonl", "all-job-ids.json"):
        if (c / name).is_file():
            write(f"suites/{rel_name}/{name}", (c / name).read_text())
    phases = [p.get("name") for p in rel.get("phases", [])] or list(PHASES)
    for ph in phases:
        d = c / ph
        if not d.is_dir():
            continue
        st = d / "stage-summary.json"
        if st.is_file():
            write(f"suites/{rel_name}/{ph}/stage-summary.json", st.read_text())
            s = json.loads(st.read_text())
            say(f"  {ph}: stage {s.get('status')} completed {s.get('n_completed')}/{s.get('total_questions')} "
                f"expected failures {s.get('n_expected_failures')} tokens {s.get('total_generation_tokens')}")
        score_dirs = sorted(d.glob("score-*")) if os.access(d, os.R_OK) else [d / "score-llama", d / "score-mistral"]
        for sd in score_dirs:
            sm = sd / "summary.json"
            if sm.is_file():
                write(f"suites/{rel_name}/{ph}/{sd.name}/summary.json", sm.read_text())
                s = json.loads(sm.read_text())
                say(f"    {sd.name}: {s.get('model')} {s.get('status')} metrics {s.get('metrics')}")
        for f in (sorted(d.glob("openalex-failures-*.jsonl")) if os.access(d, os.R_OK) else []):
            say(f"    {f.name}: {sum(1 for _ in open(f, errors='replace'))} failed lookups")
        runs = d / "runs"
        if runs.is_dir() and os.access(runs, os.R_OK):
            for arm in sorted(runs.iterdir()):
                cases = sorted(p.name for p in arm.iterdir() if p.is_dir())
                say(f"    runs/{arm.name}: {len(cases)} case directories")
    cache = c / "openalex-citation-cache.sqlite"
    if cache.is_file():
        try:
            con = sqlite3.connect(f"file:{cache}?mode=ro", uri=True, timeout=10)
            n = con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
            con.close()
        except Exception as e:
            n = f"<{type(e).__name__}>"
        say(f"  OpenAlex scorer cache: {cache.stat().st_size / 2**20:.1f} MiB, {n} responses, "
            f"readable={os.access(cache, os.R_OK)}")
write("suites/found.json", json.dumps({k: str(v) for k, v in found.items()}, indent=1) + "\n")
say(f"\nsuites with a release.json: {sorted(found)}")
say("collect done")
