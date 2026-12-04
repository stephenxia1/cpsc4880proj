"""Prepare rescoring the summary-retained (v5) run with the repaired scorer (no GPU).

The v5 judges ran from the teammate's live checkout, whose dsbench.py and OpenAlex shim predate
two fixes in commit 2816e7b: the Nuggetizer model-name fix (every nugget cell scored 0) and
the shim's quoting and quota cooldown (document importance failed from row 13 on). The other
Table 1 rows were scored from frozen code equal to 2816e7b, e.g. the v4 suite's code folder.
Read-only on the teammate's side; writes under $V5R (our scratch) and $V5_OUT (committed).
  1. scorer code: the v4 suite's frozen code (the scorer of the "Ours" row) against 2816e7b,
     its venv, and its judge script against 2816e7b's.
  2. judge resources (snapshots, eval repo, vLLM).
  3. copies each case's scorer inputs of the v5 run and, for a fidelity check, the v4 run, to
     $V5R/dsbench_63/runs/<arm>/qNN (sha256 manifest), then re-exports the v5 reports with the
     frozen code and compares them with what the original v5 judges scored.
  4. merges the suites' OpenAlex scorer caches into $V5R/openalex-citation-cache.sqlite.
  5. the original v5 scoring's failed lookups: errors, and how many the merged cache answers.
  6. DeepScholar-Bench's document-importance evaluator (does it call the judge?).
  7. the six papers no Qwen3.5 suite completed: braces in their dataset text.
  8. our OpenAlex key's remaining daily budget.
"""
import collections
import csv
import difflib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redact import Out, redact  # noqa: E402

sys.stdout = Out(sys.stdout)
sys.stderr = Out(sys.stderr)
OUT = Path(os.environ["V5_OUT"])
V5R = Path(os.environ["V5R"])
HET = Path(os.environ["V5_HET_TREE"])
TM_S = Path("/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2")
TM_P = Path("/nfs/roberts/project/cpsc4880/cpsc4880_hyx2")
V4_CODE = TM_S / "qwen35-facet-mot-v4/code"
SUITES = {"facet_mot_v5": TM_S / "qwen35-facet-mot-v5", "facet_mot_v4": TM_S / "qwen35-facet-mot-v4"}
BASE_Q = TM_P / "cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3"
EVAL = TM_P / "cpsc4880proj/third_party/deepscholar-bench"
VLLM = TM_P / "ycrc_conda/envs/mot-vllm/bin/vllm"
HET_SHA = json.loads((Path(__file__).resolve().parent / "het-2816e7b-sha256.json").read_text())
CASE_FILES = ("outcome.json", "request.json", "intro.md", "sources.json", "resources.json")
SCORER_FILES = ("experiments/deepscholar_quality/dsbench.py", "experiments/deepscholar_quality/judge_resilience.py",
                "mot/scorer_shims/sitecustomize.py", "experiments/deepscholar_baseline/exports.py",
                "experiments/deepscholar_baseline/integration.py", "experiments/deepscholar_baseline/budget.py",
                "experiments/deepscholar_baseline/launch.py", "experiments/deepscholar_baseline/runtime.py",
                "experiments/deepscholar_baseline/environment.py", "mot/policy.py")
FAILED_SIX = ("q07", "q22", "q28", "q30", "q31", "q57")
problems = []


def say(*a):
    print(*a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(ok, what):
    say(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        problems.append(what)


# ---------------------------------------------------------------- 1. scorer code
say("===== 1. scorer code: v4 suite's frozen code vs commit 2816e7b =====")
for rel in SCORER_FILES:
    p = V4_CODE / rel
    check(p.is_file() and sha(p) == HET_SHA.get(rel), f"{rel} identical")
venv = V4_CODE / ".venv"
say(f"  .venv: symlink={venv.is_symlink()} -> {os.path.realpath(venv)}")
say(f"  python: {os.path.realpath(venv / 'bin/python')}")
cfg = venv / "pyvenv.cfg"
if cfg.is_file():
    say("  pyvenv.cfg: " + " | ".join(cfg.read_text().split("\n")))
check(os.access(venv / "bin/python", os.X_OK), "frozen venv python executable")
mine, theirs = HET / "scripts/slurm/score_baseline_judge.sbatch", V4_CODE / "scripts/slurm/score_baseline_judge.sbatch"
say("  judge script, 2816e7b -> v4 frozen code:")
for line in difflib.unified_diff(mine.read_text().splitlines(), theirs.read_text().splitlines(),
                                 "2816e7b", "v4-code", lineterm="", n=1):
    say("    " + line)

# ---------------------------------------------------------------- 2. judge resources
say("\n===== 2. judge resources =====")
for slug in ("AtlaAI__Selene-1-Mini-Llama-3.1-8B", "mistralai__Mistral-Small-24B-Instruct-2501"):
    snap = Path(json.loads((BASE_Q / f"{slug}.model.json").read_text())["snapshot"])
    check((snap / "config.json").is_file(), f"{slug} snapshot {snap}")
check((EVAL / "eval").is_dir() and (EVAL / "dataset/papers_with_related_works.csv").is_file(), f"eval repo {EVAL}")
check((BASE_Q / "dependencies").is_dir() and (BASE_Q / "nltk_data").is_dir(), "scorer dependencies and nltk data")
check(os.access(VLLM, os.X_OK), "vLLM binary")

# ---------------------------------------------------------------- 3. copy runs
say("\n===== 3. scorer inputs: copies of the v5 and v4 runs =====")
manifest = {}
for arm, suite in SUITES.items():
    src_root = suite / "dsbench_63/runs" / arm
    cases = sorted(p for p in src_root.iterdir() if p.is_dir())
    if arm == "facet_mot_v5":
        say(f"  files in {cases[0].name}: " + ", ".join(f"{f.name} ({f.stat().st_size} B)" for f in sorted(cases[0].iterdir())))
    copied = same = 0
    for case in cases:
        dest = V5R / "dsbench_63/runs" / arm / case.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in CASE_FILES:
            src = case / name
            if not src.is_file():
                continue
            digest = sha(src)
            target = dest / name
            if target.exists():
                check(sha(target) == digest, f"existing copy {arm}/{case.name}/{name} unchanged")
                same += 1
            else:
                shutil.copy2(src, target)
                check(sha(target) == digest, f"copy {arm}/{case.name}/{name}")
                copied += 1
            manifest[f"{arm}/{case.name}/{name}"] = digest
    status = collections.Counter(json.loads((c / "outcome.json").read_text()).get("status") for c in cases)
    say(f"  {arm}: {len(cases)} cases from {src_root}; {copied} files copied, {same} already there; outcomes {dict(status)}")
(OUT / "run-copy-sha256.json").write_text(json.dumps(manifest, indent=0, sort_keys=True) + "\n")

say("  re-export of the v5 reports with the frozen code, against the original judges' inputs:")
original = SUITES["facet_mot_v5"] / "dsbench_63/score-llama/deepscholar_input/facet_mot_v5"
probe = r'''
import filecmp, json, sys, tempfile
from pathlib import Path
from experiments.deepscholar_baseline.exports import export
runs, original = Path(sys.argv[1]), Path(sys.argv[2])
same, differ, missing = [], [], []
with tempfile.TemporaryDirectory() as tmp:
    for run in sorted(runs.iterdir()):
        if json.loads((run / "outcome.json").read_text()).get("status") != "completed":
            continue
        fid = str(int(run.name[1:]))
        exp = export(run, Path(tmp) / fid) / "deepscholar" / "input" / fid
        ref = original / fid
        if not ref.is_dir():
            missing.append(fid); continue
        ok = all(filecmp.cmp(exp / f, ref / f, shallow=False) for f in ("paper.csv", "intro.md"))
        (same if ok else differ).append(fid)
print(json.dumps({"identical": len(same), "differ": differ, "no_original": missing}))
'''
env = dict(os.environ, PYTHONPATH=str(V4_CODE), PYTHONDONTWRITEBYTECODE="1")
r = subprocess.run([str(venv / "bin/python"), "-c", probe, str(V5R / "dsbench_63/runs/facet_mot_v5"), str(original)],
                   cwd=str(V5R), env=env, capture_output=True, text=True, timeout=600)
say("    " + (r.stdout.strip() or r.stderr.strip()[-2000:]))
try:
    res = json.loads(r.stdout.strip().splitlines()[-1])
    check(res["identical"] == 57 and not res["differ"], "57 re-exported v5 reports identical to the originally scored ones")
except (ValueError, IndexError, KeyError):
    check(False, "re-export probe ran")

# ---------------------------------------------------------------- 4. OpenAlex cache
say("\n===== 4. OpenAlex scorer cache =====")
caches = {}
# The teammate's scratch root is traverse-only (not listable), so name the suites seen in 041/042.
CACHE_SUITES = (
    "qwen35-simple-v1", "qwen35-facet-mot-v1", "qwen35-facet-mot-v2", "qwen35-facet-mot-v3",
    "qwen35-facet-mot-v4", "qwen35-facet-mot-v5", "qwen35-facet-mot-outline-v1",
    "qwen35-baselines-1m-v1", "qwen35-baselines-1m-v2", "qwen35-baselines-1m-v3",
    "qwen35-baselines-1m-v4-dsbench", "qwen35-baselines-1m-v5-dsbench", "qwen35-baselines-1m-v6-dsbench",
    "qwen35-baselines-1m-v7-dsbench", "qwen35-baselines-1m-v8-dsbench",
    "qwen35-planner-tools-1m-dsbench-v1", "qwen35-planner-tools-1m-dsbench-v2",
    "qwen35-postfilter-hop-v1", "qwen35-postfilter-hop-provider-retry-v1",
    "qwen35-augmented-hop-v1", "qwen35-augmented-hop-provider-retry-v1",
    "qwen35-forced-ablation-v1", "qwen35-forced-ablation-v1/nugget-repair",
    "qwen35-forced-ablation-v1/hop-importance-repair", "qwen35-forced-ablation-v1/hop-importance-repair-v2",
)
for suite in (TM_S / s for s in CACHE_SUITES):
    c = suite / "openalex-citation-cache.sqlite"
    try:
        if c.is_file():
            st = c.stat()
            caches.setdefault((st.st_dev, st.st_ino), []).append(c)
    except OSError:
        pass


def ro_uri(path):
    return f"file:{path}?mode=ro"


def count(path, uri=False):
    con = sqlite3.connect(path, uri=uri, timeout=30)
    try:
        return con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    finally:
        con.close()


distinct = []
for key, paths in caches.items():
    real = paths[0]
    try:
        n = count(ro_uri(real), uri=True)
        mode = "ro"
    except sqlite3.Error:
        n = count(f"file:{real}?immutable=1", uri=True)
        mode = "immutable"
    distinct.append((n, real, mode))
    say(f"  {n:6d} responses, {real.stat().st_size / 2**20:7.1f} MiB, shared by: " + ", ".join(p.parent.name for p in paths))
distinct.sort(reverse=True)
merged = V5R / "openalex-citation-cache.sqlite"
if not distinct and not merged.exists():
    check(False, "found at least one suite OpenAlex cache")
    say("problems: " + json.dumps(problems))
    sys.exit(1)
if not merged.exists():
    n0, biggest, mode = distinct[0]
    src = sqlite3.connect(f"file:{biggest}?mode=ro" if mode == "ro" else f"file:{biggest}?immutable=1", uri=True)
    building = merged.with_suffix(".building")
    building.unlink(missing_ok=True)
    dst = sqlite3.connect(f"file:{building}", uri=True)  # uri=True so ATTACH reads the ?mode= URIs below
    src.backup(dst)
    src.close()
    for n, other, mode in distinct[1:]:
        uri = f"file:{other}?mode=ro" if mode == "ro" else f"file:{other}?immutable=1"
        dst.execute("ATTACH DATABASE ? AS src", (uri,))
        before = dst.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        dst.execute("INSERT OR IGNORE INTO responses (url, body) SELECT url, body FROM src.responses")
        dst.commit()
        after = dst.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        dst.execute("DETACH DATABASE src")
        say(f"  merged {other.parent.name}: +{after - before}")
    dst.execute("DROP TABLE IF EXISTS cooldown")
    dst.commit()
    dst.execute("PRAGMA journal_mode=DELETE")
    dst.close()
    os.replace(building, merged)
say(f"  merged cache {merged}: {count(str(merged))} responses")

# ---------------------------------------------------------------- 5. original failed lookups
say("\n===== 5. original v5 scoring: failed OpenAlex lookups =====")
HOST = "https://api.openalex.org/"


def repaired_url(url):  # the URL rewrite of 2816e7b's shim
    prefix = HOST + "works?search="
    if url.startswith(prefix) and "&mailto=" in url:
        title, mail = url[len(prefix):].rsplit("&mailto=", 1)
        if any(c in title for c in "&\n#+%"):
            return HOST + "works?" + urlencode({"search": title, "mailto": mail})
    return url


con = sqlite3.connect(merged)
v5_dir = SUITES["facet_mot_v5"] / "dsbench_63"
urls = set()
for f in sorted(v5_dir.glob("openalex-failures-*.jsonl")):
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    errs = collections.Counter(re.sub(r"\d{3,}", "N", str(r.get("error")))[:90] for r in rows)
    say(f"  {f.name}: {len(rows)} failures, {len({r['url'] for r in rows})} distinct URLs; errors: {errs.most_common(6)}")
    urls |= {r["url"] for r in rows}
fixed = {repaired_url(u) for u in urls}
hit = sum(1 for u in fixed if con.execute("SELECT 1 FROM responses WHERE url = ?", (u,)).fetchone())
kinds = collections.Counter(u[len(HOST):].split("?")[0] for u in fixed)
say(f"  distinct failed URLs: {len(urls)}; after the URL repair {len(fixed)}; endpoints {dict(kinds)}")
say(f"  answered by the merged cache: {hit}; still to fetch: {len(fixed) - hit}")
say(f"  URLs the repair rewrites: {sum(1 for u in urls if repaired_url(u) != u)}")
con.close()

# ---------------------------------------------------------------- 6. evaluator source
say("\n===== 6. DeepScholar-Bench document-importance evaluator =====")
for p in sorted((EVAL / "eval").rglob("*.py")):
    text = p.read_text(errors="replace")
    if "importance" in p.name or "openalex" in text.lower():
        say(f"--- {p.relative_to(EVAL)} ({len(text.splitlines())} lines)")
        if "importance" in p.name:
            say(text)
        else:
            for i, line in enumerate(text.splitlines(), 1):
                if re.search(r"openalex|mailto|requests\.get|cited_by", line, re.I):
                    say(f"  {i}: {line.strip()[:200]}")

# ---------------------------------------------------------------- 7. the six failing papers
say("\n===== 7. papers no Qwen3.5 suite completed: braces in their dataset text =====")
stage = json.loads((v5_dir / "stage-summary.json").read_text())
ids = {g["case_id"]: g["example_id"] for g in stage["generation"]}
csv.field_size_limit(sys.maxsize)
with open(EVAL / "dataset/papers_with_related_works.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
say(f"  dataset columns: {list(rows[0])}")
for case in FAILED_SIX:
    aid = ids[case].split("v")[0]
    match = [(i, r) for i, r in enumerate(rows) if any(aid in str(v) for v in r.values())]
    for i, r in match[:1]:
        hits = {k: sorted(set(re.findall(r"\{[^{}]{0,40}\}", v)))[:6] for k, v in r.items() if v and "{" in v}
        say(f"  {case} {ids[case]} row {i}: " + json.dumps({k: v for k, v in hits.items() if v})[:600])
    if not match:
        say(f"  {case} {ids[case]}: not found in the dataset csv")

# ---------------------------------------------------------------- 8. OpenAlex budget
say("\n===== 8. OpenAlex budget (our key) =====")
key = os.environ.get("OPENALEX_API_KEY", "").strip()
say(f"  OPENALEX_API_KEY set: {'yes' if key else 'no'}")
if key:
    import httpx
    try:
        rr = httpx.get("https://api.openalex.org/rate-limit", params={"api_key": key}, timeout=40)
        rl = rr.json().get("rate_limit", {}) if rr.status_code == 200 else {}
        say(f"  /rate-limit HTTP {rr.status_code}: " + json.dumps({k: rl.get(k) for k in (
            "daily_budget_usd", "daily_used_usd", "daily_remaining_usd", "resets_at")}))
    except Exception as e:  # noqa: BLE001
        say(f"  /rate-limit failed: {type(e).__name__}")

say("\nproblems: " + (json.dumps(problems) if problems else "none"))
sys.exit(1 if problems else 0)
