"""Locate the summary-retained (v5) DeepScholar-Bench run of the deepscholar-mot-het study.

Read-only, no GPU. Run from the checkout by scripts/plans/v5_locate.sh. It reports:
  1. which group directories this account can read;
  2. benchmark suites (release.json), run directories (runs/<arm>/) and copies of the
     pipeline code (facet_mot.py) in the readable places, with v5 candidates summarized;
  3. whether found code matches the code a suite recorded (orchestration_sha256) and the
     teammate's commit 2816e7b;
  4. the resources a rerun or rescore would need (weights, kernel cache, vLLM, judges,
     scorer data, OpenAlex cache);
  5. OpenAlex quota for this checkout's key.
It prints JSON fields and file names only, never file contents or keys; all output passes
through a redactor that masks this checkout's .env values and key-like URL parameters.
"""
import collections
import hashlib
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

CHECKOUT = Path.cwd()
HOME = Path.home()
USER = os.environ.get("USER") or HOME.name
TEAMMATE = "cpsc4880_hyx2"
BASES = [Path("/nfs/roberts/project/cpsc4880"), Path("/nfs/roberts/scratch/cpsc4880")]
HET_SHA = json.loads((CHECKOUT / "scripts/v5/het-2816e7b-sha256.json").read_text())
KNOWN_ARMS = {"facet_mot", "facet_mot_outline", "facet_mot_v2", "facet_mot_v3", "facet_mot_v4"}


# ---------------------------------------------------------------- redaction
def _secrets():
    values = set()
    try:
        from dotenv import dotenv_values
        for k, v in dotenv_values(CHECKOUT / ".env").items():
            if v and len(v.strip()) >= 6 and re.search(r"KEY|TOKEN|SECRET|PASS", k, re.I):
                values.add(v.strip())
    except Exception:
        pass
    for k, v in os.environ.items():
        if v and len(v.strip()) >= 6 and re.search(r"API_KEY|TOKEN|SECRET|PASSWORD", k):
            values.add(v.strip())
    return sorted(values, key=len, reverse=True)


SECRETS = _secrets()
PATTERNS = [
    (re.compile(r"(api[_-]?key|apikey|x-api-key|token|mailto|email)(=|\":\s*\"|:\s*)([^&\s\"',}]+)", re.I),
     r"\1\2[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{10,}"), "[REDACTED]"),
    (re.compile(r"Bearer\s+\S+"), "Bearer [REDACTED]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
]


def redact(text):
    for s in SECRETS:
        text = text.replace(s, "[REDACTED]")
    for pat, rep in PATTERNS:
        text = pat.sub(rep, text)
    return text


class _Out:
    def __init__(self, stream):
        self.stream = stream

    def write(self, s):
        return self.stream.write(redact(s))

    def flush(self):
        self.stream.flush()


sys.stdout = _Out(sys.stdout)
sys.stderr = _Out(sys.stderr)


def say(*a):
    print(*a, flush=True)


def section(title):
    say(f"\n===== {title} =====")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mode(path):
    try:
        st = os.stat(path)
        import grp
        import pwd
        try:
            owner = pwd.getpwuid(st.st_uid).pw_name
        except KeyError:
            owner = str(st.st_uid)
        try:
            group = grp.getgrgid(st.st_gid).gr_name
        except KeyError:
            group = str(st.st_gid)
        return f"{stat.filemode(st.st_mode)} {owner}:{group}"
    except OSError as e:
        return f"<{type(e).__name__}>"


def readable_dir(path):
    return os.access(path, os.R_OK | os.X_OK) and os.path.isdir(path)


def mtime(path):
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.stat(path).st_mtime))
    except OSError:
        return "?"


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception as e:
        return {"__error__": type(e).__name__}


def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"<{type(e).__name__}>"


# ---------------------------------------------------------------- 1. access
section("1. identity and access")
say(f"user {USER}; groups {run(['id', '-Gn'])}; host {os.uname().nodename}; "
    f"utc {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
say(f"checkout {CHECKOUT} at {run(['git', 'rev-parse', '--short', 'HEAD'])}; "
    f"MOT_DATA={os.environ.get('MOT_DATA')}")
readable_roots = []
for base in BASES:
    say(f"{base}: {mode(base)}")
    if not readable_dir(base):
        continue
    entries = sorted(os.scandir(base), key=lambda e: e.name)
    readable = [e for e in entries if e.is_dir() and readable_dir(e.path)]
    say(f"  {len(entries)} entries; readable by this account: {len(readable)}")
    for e in readable:
        say(f"    {e.name:24s} {mode(e.path)}")
    others = [e.name for e in entries if not e.name.startswith("cpsc4880_")]
    if others:
        say(f"  non-user entries: {others}")
    for name in (TEAMMATE, USER):
        p = base / name
        say(f"  {name}: {mode(p)} readable={readable_dir(p)}")
        if readable_dir(p):
            readable_roots.append(p)
for p in (Path(os.path.expanduser(f"~{TEAMMATE}")), HOME):
    say(f"home {p}: {mode(p)} readable={readable_dir(p)}")
if HOME not in readable_roots:
    readable_roots.append(HOME)
# A second pass (scripts/plans/v5_probe_paths.sh) walks only the roots probe_paths.py found.
if os.environ.get("V5_LOCATE_ROOTS_FILE"):
    listed = Path(os.environ["V5_LOCATE_ROOTS_FILE"]).read_text().split()
    readable_roots = [Path(p) for p in listed if readable_dir(p)]
    say(f"walking only the probed roots: {[str(p) for p in readable_roots]}")

for root in readable_roots:
    if TEAMMATE not in str(root):
        continue
    say(f"\nlayout of {root} (two levels, names only):")
    try:
        for e in sorted(os.scandir(root), key=lambda e: e.name):
            if e.is_dir(follow_symlinks=False):
                kids = []
                if readable_dir(e.path):
                    try:
                        kids = sorted(k.name for k in os.scandir(e.path))
                    except OSError:
                        kids = ["<unreadable>"]
                say(f"  {e.name}/ [{mode(e.path)}] {mtime(e.path)}: {kids[:40]}{' ...' if len(kids) > 40 else ''}")
            else:
                say(f"  {e.name}")
    except OSError as e:
        say(f"  <{type(e).__name__}>")


# ---------------------------------------------------------------- 2. walk
PRUNE = {".git", ".venv", "venv", "site-packages", "node_modules", "__pycache__", "pkgs", "blobs",
         "nltk_data", "exports_tmp", "deepscholar_input", "fixed_nuggets", ".bootstrap", "build",
         "cuda-cache", "inductor-cache", "lib", "include", "share", "wandb", "dataset", "dist-packages"}
MODEL_DIRS = {"models--Qwen--Qwen3.5-122B-A10B", "models--AtlaAI--Selene-1-Mini-Llama-3.1-8B",
              "models--mistralai--Mistral-Small-24B-Instruct-2501"}
NAME_HINT = re.compile(r"v5|facet|retain|summary[-_]?kept|bg[-_]?keep|neutral", re.I)
found = collections.defaultdict(list)


def walk(root, max_depth=7, budget_s=600):
    start = time.time()
    stack = [(Path(root), 0)]
    n = 0
    while stack:
        if time.time() - start > budget_s:
            say(f"  walk of {root} stopped at the time budget after {n} directories")
            return
        path, depth = stack.pop()
        n += 1
        try:
            entries = list(os.scandir(path))
        except OSError:
            continue
        for e in entries:
            name = e.name
            try:
                is_dir = e.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                full = Path(e.path)
                if name in MODEL_DIRS:
                    found["model"].append(full)
                    continue
                if name == "envs" or name.startswith("score-") or name in PRUNE:
                    if name == "envs":
                        found["conda_envs"].append(full)
                    continue
                if name == "runs":
                    found["runs"].append(full)
                    continue
                if NAME_HINT.search(name):
                    found["named"].append(full)
                if depth + 1 <= max_depth:
                    stack.append((full, depth + 1))
            else:
                full = Path(e.path)
                if name == "release.json" and depth <= 4:
                    found["release"].append(full)
                elif name == "facet_mot.py":
                    found["facet_code"].append(full)
                elif name == "queue_baselines.py":
                    found["ds_root"].append(full.parent.parent)
                elif name.endswith(".model.json"):
                    found["judge_pointer"].append(full)
                elif name == "openalex-citation-cache.sqlite":
                    found["oa_cache"].append(full)
                elif name in ("stage-summary.json", "submission.jsonl") and depth <= 5:
                    found[name].append(full)
    say(f"  walked {root}: {n} directories in {time.time() - start:.0f}s")


section("2. search (release.json, runs/<arm>/, facet_mot.py, model caches)")
for root in readable_roots:
    walk(root)
say("directories whose names suggest v5/facet/retained (first 150):")
for p in sorted(set(found["named"]))[:150]:
    say(f"  {p}  {mtime(p)}")


# ---------------------------------------------------------------- runs
section("3. run directories (runs/<arm>/), by arm")
facet_runs = []
for runs in sorted(set(found["runs"])):
    try:
        arms = sorted((e for e in os.scandir(runs) if e.is_dir()), key=lambda e: e.name)
    except OSError:
        continue
    for arm in arms:
        cases = [c for c in os.scandir(arm.path) if c.is_dir()]
        if not cases:
            continue
        is_facet = "facet" in arm.name or "v5" in arm.name
        line = f"{runs}/{arm.name}: {len(cases)} cases"
        if is_facet or len(cases) >= 40:
            statuses, archs, newest = collections.Counter(), collections.Counter(), 0
            for c in cases:
                o = Path(c.path) / "outcome.json"
                if o.exists():
                    d = load_json(o)
                    statuses[d.get("status")] += 1
                    archs[d.get("architecture")] += 1
                    newest = max(newest, o.stat().st_mtime)
                else:
                    statuses["<no outcome>"] += 1
            line += (f"; status {dict(statuses)}; architecture {dict(archs)}; "
                     f"newest {time.strftime('%Y-%m-%d %H:%M', time.localtime(newest)) if newest else '-'}")
            if is_facet:
                facet_runs.append((Path(arm.path), dict(archs)))
        say(line)


# ---------------------------------------------------------------- suites
section("4. suites (release.json)")


def summarize_score(path):
    s = load_json(path)
    if "__error__" in s:
        return f"{path.parent.name}: {s['__error__']}"
    out = [f"{path.parent.name}: model {s.get('model')} status {s.get('status')} count {s.get('count')} "
           f"metrics {s.get('metrics')}"]
    for arm, a in (s.get("arms") or {}).items():
        out.append(f"    arm {arm}: n_parsed {a.get('n_parsed')}")
        errs = collections.defaultdict(collections.Counter)
        for q, cells in (a.get("per_question") or {}).items():
            for m, c in cells.items():
                if c.get("status") != "completed":
                    errs[m][f"{c.get('status')}:{c.get('error_type')}"] += 1
        for m, t in (a.get("metric_counts") or {}).items():
            out.append(f"      {m:24s} done {t.get('completed_count')} failed {t.get('failed_count')} "
                       f"pending {t.get('pending_count')} mean_valid {t.get('mean_valid')} "
                       f"mean_all {t.get('mean_all_questions')} {dict(errs.get(m, {}))}")
        if a.get("per_metric_all_zero_for_expected_failures"):
            out.append(f"      zero-for-expected-failures: {a['per_metric_all_zero_for_expected_failures']}")
    return "\n  ".join(out)


facet_suites = []
for rel in sorted(set(found["release"])):
    r = load_json(rel)
    if not isinstance(r, dict) or "phases" not in r:
        continue
    arch = r.get("architecture")
    suite_root = rel.parent
    interesting = ("facet" in str(arch)) or ("v5" in suite_root.name) or (arch not in KNOWN_ARMS | {
        "deepscholar", "planner_tools", "planner_search_hop", "planner_search_read",
        "planner_augmented_hop", "postfilter_hop", "simple"})
    phases = [(p.get("name"), p.get("count"), p.get("benchmark"), p.get("retry_rows")) for p in r["phases"]]
    say(f"\n{rel} [{mtime(rel)}]: suite {r.get('suite')} arch {arch} output_root {r.get('output_root')}")
    say(f"  phases {phases}; score_arms {r.get('score_arms')}; score_metrics {r.get('score_metrics')}")
    if not interesting:
        for ph in r["phases"]:
            st = suite_root / ph["name"] / "stage-summary.json"
            if st.exists():
                d = load_json(st)
                say(f"  {ph['name']}: stage {d.get('status')} completed {d.get('n_completed')}/"
                    f"{d.get('total_questions')} tokens {d.get('total_generation_tokens')}")
        continue
    facet_suites.append((rel, r))
    ms = r.get("model_snapshot", {})
    say(f"  model {ms.get('model')} rev {ms.get('revision')} snapshot {ms.get('snapshot')}")
    say(f"  kernel {r.get('kernel_preflight', {}).get('library')}; limits {r.get('limits')}; "
        f"reasoning {r.get('reasoning')}; judges {r.get('judges')}")
    say(f"  carry_over {len(r.get('carry_over', []))}; other keys "
        f"{sorted(set(r) - {'phases', 'model_snapshot', 'kernel_preflight', 'orchestration_sha256', 'artifact_sha256', 'limits', 'carry_over'})}")
    orch = r.get("orchestration_sha256", {})
    keyfiles = [k for k in orch if re.search(r"facet_mot|comparison|runtime|integration|qwen35_|dsbench|"
                                            r"sitecustomize|run_baseline_shard|baseline_release", k)]
    say(f"  orchestration files {len(orch)}; vs 2816e7b: "
        f"{sum(HET_SHA.get(k) == v for k, v in orch.items())} same, "
        f"{sum(k in HET_SHA and HET_SHA[k] != v for k, v in orch.items())} differ, "
        f"{sum(k not in HET_SHA for k in orch)} not in reference")
    for k in sorted(keyfiles):
        tag = "same as 2816e7b" if HET_SHA.get(k) == orch[k] else ("DIFFERS from 2816e7b" if k in HET_SHA else "not in reference")
        say(f"    {k}: {orch[k][:16]} ({tag})")
    for ph in r["phases"]:
        out = suite_root / ph["name"]
        if not out.exists():
            say(f"  {ph['name']}: no output directory")
            continue
        say(f"  {ph['name']}/ contains {sorted(e.name for e in os.scandir(out))}")
        st = out / "stage-summary.json"
        if st.exists():
            d = load_json(st)
            gen = d.get("generation", [])
            done = [g for g in gen if g.get("status") == "completed"]
            toks = [g.get("tokens", 0) for g in done]
            say(f"  stage-summary: status {d.get('status')} completed {d.get('n_completed')}/{d.get('total_questions')} "
                f"total tokens {d.get('total_generation_tokens')} mean tokens over completed "
                f"{(sum(toks) / len(toks)) if toks else None}")
            for g in gen:
                if g.get("status") != "completed":
                    say(f"    {g.get('case_id')}: {g.get('status')} expected_failure={g.get('expected_failure')} "
                        f"provider={g.get('provider_interruption')} tokens={g.get('tokens')} "
                        f"error={str(g.get('error'))[:140]}")
        for sc in sorted(out.glob("score-*/summary.json")):
            say("  " + summarize_score(sc))
        for f in sorted(out.glob("openalex-failures-*.jsonl")):
            n = sum(1 for _ in open(f, errors="replace"))
            say(f"  {f.name}: {n} failed lookups")
    sub = suite_root / "submission.jsonl"
    if sub.exists():
        say(f"  submission.jsonl: {[json.loads(l).get('name') + ':' + json.loads(l).get('job_id') for l in sub.read_text().splitlines() if l.strip()]}")
    for f in sorted(suite_root.glob("*")):
        if f.is_file() and f.name not in ("release.json", "submission.jsonl"):
            say(f"  suite file {f.name} ({f.stat().st_size} bytes, {mtime(f)})")

say("\nstage-summary.json / submission.jsonl files outside release roots:")
roots = {rel.parent for rel in found["release"]}
for key in ("stage-summary.json", "submission.jsonl"):
    for p in sorted(set(found[key])):
        if not any(r in p.parents or r == p.parent for r in roots):
            say(f"  {p} [{mtime(p)}]")


# ---------------------------------------------------------------- code
section("5. pipeline code copies (facet_mot.py) and checkouts")
code_roots = {}
for f in sorted(set(found["facet_code"])):
    root = f.parents[2]
    text = f.read_text(errors="replace")
    arms = re.findall(r"^([A-Z0-9_]*ARM)\s*=\s*\"([^\"]+)\"", text, re.M)
    rel = "experiments/deepscholar_baseline/facet_mot.py"
    say(f"{f} [{mtime(f)}] sha {sha(f)[:16]} "
        f"({'same as' if HET_SHA.get(rel) == sha(f) else 'differs from'} 2816e7b); arms {arms}; "
        f"'v5' occurrences {text.count('v5')}")
    code_roots[root] = True
for root in sorted(set(found["ds_root"]) | set(code_roots)):
    say(f"\ncheckout {root} [{mode(root)}]")
    diffs = []
    for k, v in sorted(HET_SHA.items()):
        p = root / k
        if p.exists():
            try:
                if sha(p) != v:
                    diffs.append(f"{k} [{mtime(p)}]")
            except OSError:
                diffs.append(f"{k} <unreadable>")
    say(f"  files differing from 2816e7b: {diffs}")
    if (root / ".git").exists():
        g = ["git", "-c", "safe.directory=*", "-C", str(root)]
        say(f"  git HEAD {run(g + ['log', '-1', '--format=%h %ad %s', '--date=iso'])}; "
            f"branch {run(g + ['rev-parse', '--abbrev-ref', 'HEAD'])}")
        st = run(g + ["status", "--porcelain", "--untracked-files=normal"]).splitlines()
        say(f"  git status ({len(st)} entries; relevant ones):")
        for line in st:
            if re.search(r"experiments/|configs/|scripts/|mot/", line):
                say(f"    {line}")
        say("  git diff --stat HEAD (tail): " + " | ".join(run(g + ["diff", "--stat", "HEAD"]).splitlines()[-25:]))
    for venv in (root / ".venv/bin/python",):
        say(f"  {venv}: exists={venv.exists()} executable={os.access(venv, os.X_OK)}")
    logs = root / "logs"
    if readable_dir(logs):
        names = sorted(logs.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        say(f"  newest logs: {[(p.name, mtime(p)) for p in names[:40]]}")

say("\ncross-check of each facet suite's recorded code against each checkout:")
for rel, r in facet_suites:
    orch = r.get("orchestration_sha256", {})
    for root in sorted(set(found["ds_root"]) | set(code_roots)):
        same, differ, missing = 0, [], []
        for k, v in orch.items():
            p = root / k
            if not p.exists():
                missing.append(k)
            elif sha(p) == v:
                same += 1
            else:
                differ.append(k)
        say(f"  suite {rel.parent.name} vs {root}: {same}/{len(orch)} same; differ {differ[:30]}; missing {missing[:10]}")


# ---------------------------------------------------------------- resources
section("6. resources for a rerun or rescore")
snapshots = {}
for rel, r in facet_suites:
    ms = r.get("model_snapshot") or {}
    if ms.get("snapshot"):
        snapshots[ms["snapshot"]] = (ms, r.get("kernel_preflight") or {})
for snap, (ms, kernel) in snapshots.items():
    p = Path(snap)
    say(f"weights {snap}: readable={readable_dir(p)}")
    if readable_dir(p):
        st = list(p.glob("*.safetensors"))
        size = 0
        for f in st:
            try:
                size += os.stat(f).st_size
            except OSError:
                pass
        ok = {n: (os.access(p / n, os.R_OK) and sha(p / n) == d) for n, d in ms.get("metadata_sha256", {}).items()}
        say(f"  {len(st)} safetensors, {size / 2**30:.1f} GiB; metadata matches release: {ok}")
    lib = kernel.get("library")
    if lib:
        ok = os.access(lib, os.R_OK) and sha(lib) == kernel.get("library_sha256")
        say(f"kernel cache {lib}: readable={os.access(lib, os.R_OK)} matches release={ok}")
for m in sorted(set(found["model"])):
    snaps = sorted((m / "snapshots").glob("*")) if readable_dir(m / "snapshots") else []
    say(f"model cache {m}: snapshots {[s.name for s in snaps]}")
for envs in sorted(set(found["conda_envs"])):
    for env in sorted(envs.glob("*")):
        vl = sorted(env.glob("lib/python3*/site-packages/vllm-*.dist-info"))
        say(f"conda env {env}: python={os.access(env / 'bin/python', os.X_OK)} "
            f"vllm={[v.name for v in vl]} vllm_bin_exec={os.access(env / 'bin/vllm', os.X_OK)}")
for ptr in sorted(set(found["judge_pointer"])):
    d = load_json(ptr)
    snap = d.get("snapshot")
    say(f"judge pointer {ptr}: snapshot {snap} readable={readable_dir(snap) if snap else None}")
for c in sorted(set(found["oa_cache"])):
    try:
        con = sqlite3.connect(f"file:{c}?mode=ro", uri=True, timeout=10)
        n = con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        con.close()
    except Exception as e:
        n = f"<{type(e).__name__}>"
    say(f"OpenAlex scorer cache {c}: {os.stat(c).st_size / 2**20:.1f} MiB, rows {n}, readable={os.access(c, os.R_OK)}")
tp = Path(f"/nfs/roberts/project/cpsc4880/{TEAMMATE}/cpsc4880proj/third_party/deepscholar-bench")
base_q = Path(f"/nfs/roberts/project/cpsc4880/{TEAMMATE}/cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3")
for p in (tp, tp / "eval", tp / "dataset", base_q, base_q / "dependencies", base_q / "nltk_data",
          CHECKOUT / "third_party/deepscholar-bench", Path(f"/nfs/roberts/project/cpsc4880/{TEAMMATE}/ycrc_conda/envs/mot-vllm/bin/vllm")):
    say(f"{p}: {mode(p)} readable={os.access(p, os.R_OK)}")
for repo in (tp, CHECKOUT / "third_party/deepscholar-bench"):
    if (repo / ".git").exists():
        say(f"  {repo} at {run(['git', '-c', 'safe.directory=*', '-C', str(repo), 'rev-parse', 'HEAD'])}")
for name in ("important_citations.csv", "papers_with_related_works.csv"):
    vals = []
    for repo in (tp, CHECKOUT / "third_party/deepscholar-bench"):
        p = repo / "dataset" / name
        vals.append(sha(p)[:16] if os.access(p, os.R_OK) else "-")
    say(f"  dataset/{name}: teammate {vals[0]} ours {vals[1]}")


# ---------------------------------------------------------------- OpenAlex
section("7. OpenAlex quota (this checkout's key)")
try:
    import httpx
    from dotenv import dotenv_values
    key = (dotenv_values(CHECKOUT / ".env").get("OPENALEX_API_KEY") or "").strip()
    say(f"OPENALEX_API_KEY in .env: {'yes' if key else 'no'}")
    if key:
        r = httpx.get("https://api.openalex.org/rate-limit", params={"api_key": key}, timeout=40)
        say(f"/rate-limit: HTTP {r.status_code}")
        try:
            say(json.dumps(r.json(), indent=1)[:2500])
        except Exception:
            say(r.text[:400])
        hdr = {k: v for k, v in r.headers.items() if re.search(r"rate|limit|credit|remain|reset|cost", k, re.I)}
        say(f"headers: {hdr}")
except Exception as e:
    say(f"OpenAlex check failed: {type(e).__name__}")
say("\nlocate done")
