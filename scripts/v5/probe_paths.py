"""Second v5 probe: exact paths, since the teammate's top directories are traverse-only (2711).

Read-only, no GPU. Run from the checkout by scripts/plans/v5_probe_paths.sh.
  A. Slurm accounting for the teammate's DeepScholar-Bench jobs: work directory, and from the
     stored job environment only these path/selection variables (never any other variable):
     DS_ROOT, DS_SUITE_ROOT, DS_SUITE_RELEASE, DS_OUTPUT_ROOT, DS_ARM, DS_PHASE, DS_CONFIG,
     DS_SCORE_OUTPUT, DS_SCORE_METRICS, DS_SCORE_ROWS, DS_SCORE_ARMS, DS_JUDGE_MODEL.
  B. Whether this account can reach each known or discovered path (stat and access only).
  C. This account's own weights, judges and environments.
  D. OpenAlex quota left on this checkout's key.
Writes the readable roots it finds to $V5_ROOTS_FILE for locate.py to summarize.
Same redaction as locate.py: keys from .env, key-like URL parameters and e-mail addresses.
"""
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

CHECKOUT = Path.cwd()
TM = "cpsc4880_hyx2"
P = Path(f"/nfs/roberts/project/cpsc4880/{TM}")
S = Path(f"/nfs/roberts/scratch/cpsc4880/{TM}")
ARM_RE = r'^([A-Z0-9_]*ARM)\s*=\s*"([^"]+)"'
ALLOW = ("DS_ROOT", "DS_SUITE_ROOT", "DS_SUITE_RELEASE", "DS_OUTPUT_ROOT", "DS_ARM", "DS_PHASE",
         "DS_CONFIG", "DS_SCORE_OUTPUT", "DS_SCORE_METRICS", "DS_SCORE_ROWS", "DS_SCORE_ARMS",
         "DS_JUDGE_MODEL")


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


def section(t):
    say(f"\n===== {t} =====")


def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except Exception as e:
        return 1, "", f"<{type(e).__name__}>"


def probe(path):
    """stat/access only; returns a short description and whether it is usable."""
    path = Path(path)
    try:
        st = os.stat(path)
    except PermissionError:
        return "no permission to stat (a parent is not traversable)", False
    except FileNotFoundError:
        return "missing (or hidden by an unreadable parent)", False
    except OSError as e:
        return f"<{type(e).__name__}>", False
    kind = "dir" if stat.S_ISDIR(st.st_mode) else "file"
    if kind == "dir":
        r, x = os.access(path, os.R_OK), os.access(path, os.X_OK)
        use = f"list={'yes' if r else 'no'} enter={'yes' if x else 'no'}"
        ok = x
    else:
        r = os.access(path, os.R_OK)
        use = f"read={'yes' if r else 'no'} exec={'yes' if os.access(path, os.X_OK) else 'no'}"
        ok = r
    mt = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
    return f"{kind} {stat.filemode(st.st_mode)} {mt} {use}", ok


def show(path, label=""):
    desc, ok = probe(path)
    say(f"  {label + ': ' if label else ''}{path}: {desc}")
    return ok


# ---------------------------------------------------------------- A. Slurm accounting
section("A. teammate's DeepScholar-Bench jobs (Slurm accounting)")
fields = "JobID,JobName%60,Partition,State,Start,WorkDir%200"
code, out, err = run(["sacct", "-u", TM, "-S", "2026-11-20", "-X", "-n", "-P", "-o", fields])
jobs = []
for line in out.splitlines():
    parts = line.split("|")
    if len(parts) < 6:
        continue
    jid, name, part, state, start, wd = parts[:6]
    if re.search(r"(base|judge|gate)-(dsbench|researchqa)", name) or "importance" in name or "nugget" in name:
        jobs.append(dict(id=jid, name=name, partition=part, state=state, start=start, workdir=wd))
say(f"sacct exit {code}; {len(jobs)} DeepScholar/ResearchQA jobs since 2026-11-20 {err.strip()[:200]}")
workdirs = sorted({j["workdir"] for j in jobs if j["workdir"]})
say(f"work directories: {workdirs}")

code, out, err = run(["sacct", "--help"])
has_env = "--env-vars" in out
say(f"sacct supports --env-vars: {has_env}")
env_by_job = {}
if has_env:
    for j in jobs:
        if not re.search(r"dsbench", j["name"]):
            continue
        c, o, e = run(["sacct", "-j", j["id"], "--env-vars"], timeout=60)
        vals = {}
        for line in o.splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k in ALLOW:
                vals[k] = v
        env_by_job[j["id"]] = vals
        note = "" if vals else f"(no allowed variables; exit {c}: {e.strip()[:120]})"
        say(f"  {j['id']} {j['name']} {j['state']} {j['start']}: "
            f"{json.dumps(vals, sort_keys=True) if vals else note}")
else:
    for j in jobs:
        if "dsbench" in j["name"]:
            say(f"  {j['id']} {j['name']} {j['state']} {j['start']} workdir {j['workdir']}")


# ---------------------------------------------------------------- B. reachability
section("B. reachability of known and discovered paths")
QWEN = S / "qwen35-research/hf/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/dc4d348443bc740c68e2d77492492c11606384d5"
BASE_Q = P / "cpsc4880proj-deepscholar-baseline/quality/matched-300k-v3"
known = {
    "teammate project": P, "teammate scratch": S,
    "teammate checkout (judge scripts)": P / "cpsc4880proj-deepscholar-baseline",
    "teammate original checkout": P / "cpsc4880proj",
    "deepscholar-bench": P / "cpsc4880proj/third_party/deepscholar-bench",
    "deepscholar-bench eval": P / "cpsc4880proj/third_party/deepscholar-bench/eval",
    "important citations": P / "cpsc4880proj/third_party/deepscholar-bench/dataset/important_citations.csv",
    "judge root": BASE_Q, "judge deps": BASE_Q / "dependencies", "nltk": BASE_Q / "nltk_data",
    "Selene pointer": BASE_Q / "AtlaAI__Selene-1-Mini-Llama-3.1-8B.model.json",
    "Mistral pointer": BASE_Q / "mistralai__Mistral-Small-24B-Instruct-2501.model.json",
    "vLLM env": P / "ycrc_conda/envs/mot-vllm", "vLLM bin": P / "ycrc_conda/envs/mot-vllm/bin/vllm",
    "Qwen3.5 research dir": S / "qwen35-research", "Qwen3.5 snapshot": QWEN,
    "Qwen3.5 config": QWEN / "config.json", "kernel build dir": S / "qwen35-research/build",
    "base suite": S / "qwen35-baselines-1m-v1", "base suite release": S / "qwen35-baselines-1m-v1/release.json",
    "dsbench manifest": S / "qwen35-baselines-1m-v1/datasets/dsbench_63.json",
}
for label, path in known.items():
    show(path, label)
for ptr in (known["Selene pointer"], known["Mistral pointer"]):
    if os.access(ptr, os.R_OK):
        snap = json.loads(ptr.read_text()).get("snapshot")
        show(snap, "  pointed snapshot")

roots = set()
for wd in workdirs:
    say(f"\nwork directory {wd}")
    if show(wd, "DS_ROOT"):
        for rel in ("experiments/deepscholar_baseline/facet_mot.py", "experiments/deepscholar_baseline/comparison.py",
                    "experiments/deepscholar_baseline/runtime.py", "scripts/queue_baselines.py",
                    "configs/deepscholar_baseline/qwen35_deepscholar.yaml", ".venv/bin/python", "logs", ".git"):
            show(Path(wd) / rel)
        f = Path(wd) / "experiments/deepscholar_baseline/facet_mot.py"
        if os.access(f, os.R_OK):
            text = f.read_text(errors="replace")
            arms_found = re.findall(ARM_RE, text, re.M)
            say(f"    facet_mot.py arms: {arms_found}")
            roots.add(str(Path(wd)))
        logs = Path(wd) / "logs"
        for j in jobs:
            if j["workdir"] == wd and "dsbench" in j["name"] and j["start"] >= "2026-12-01":
                lf = logs / f"{j['name']}-{j['id']}.log"
                if os.access(lf, os.R_OK):
                    lines = lf.read_text(errors="replace").splitlines()
                    running = [l for l in lines if re.search(r"Running \S+ q\d\d", l)]
                    arms = sorted({re.search(r"Running (\S+)", l)[1] for l in running})
                    tail = [l for l in lines if l.startswith("{") or "FAILED" in l][-4:]
                    say(f"    log {lf.name}: {len(running)} runs started, arms {arms}; "
                        f"failures/summary: {[t[:200] for t in tail]}")
                else:
                    show(lf, "log")

suites = {}
for jid, vals in env_by_job.items():
    for key in ("DS_SUITE_ROOT", "DS_OUTPUT_ROOT", "DS_SUITE_RELEASE", "DS_ROOT", "DS_SCORE_OUTPUT"):
        if vals.get(key):
            suites.setdefault(vals[key], set()).add(jid)
say("\npaths named in the job environments:")
for path in sorted(suites):
    ok = show(path, f"jobs {sorted(suites[path])[:4]}")
    pth = Path(path)
    if ok and pth.is_dir() and os.access(pth, os.R_OK):
        roots.add(path)
    if ok and pth.is_dir():
        for rel in ("release.json", "submission.jsonl", "stage-summary.json", "summary.json",
                    "openalex-citation-cache.sqlite", "runs", "dsbench_63", "dsbench_63/stage-summary.json",
                    "dsbench_63/score-llama/summary.json", "dsbench_63/score-mistral/summary.json"):
            if (pth / rel).exists() or os.path.lexists(pth / rel):
                show(pth / rel)
        arms = {v.get("DS_ARM") for v in env_by_job.values() if v.get("DS_ARM")}
        for arm in sorted(arms):
            for rel in (f"runs/{arm}/q00/outcome.json", f"runs/{arm}/q00/intro.md",
                        f"dsbench_63/runs/{arm}/q00/outcome.json"):
                if (pth / rel).exists():
                    show(pth / rel)

section("B2. group shared space")
shared = Path("/nfs/roberts/project/cpsc4880/shared")
show(shared)
try:
    for e in sorted(os.scandir(shared), key=lambda e: e.name):
        say(f"  {e.name}{'/' if e.is_dir() else ''} {probe(e.path)[0]}")
        if e.is_dir() and os.access(e.path, os.R_OK | os.X_OK):
            roots.add(e.path)
except OSError as e:
    say(f"  <{type(e).__name__}>")


# ---------------------------------------------------------------- C. own resources
section("C. this account's own weights, judges and environments")
md = Path(os.environ.get("MOT_DATA", ""))
show(md, "MOT_DATA")
for pat in ("hf/hub/models--*", "hf-judges/hub/models--*", "hf-judges/models--*", "hf-judges/*/models--*"):
    for m in sorted(md.glob(pat)):
        snaps = sorted(p.name for p in (m / "snapshots").glob("*")) if (m / "snapshots").is_dir() else []
        say(f"  {m.relative_to(md)}: snapshots {snaps}")
for ptr in sorted(md.glob("**/*.model.json"))[:20]:
    try:
        say(f"  pointer {ptr}: {json.loads(ptr.read_text()).get('snapshot')}")
    except Exception as e:
        say(f"  pointer {ptr}: <{type(e).__name__}>")
code, out, err = run([str(CHECKOUT / ".venv/bin/python"), "-c",
                      "import importlib.metadata as m, sys\n"
                      "print(sys.version.split()[0])\n"
                      "for p in ('lotus-ai','litellm','openai','pandas','tokenizers','httpx','vllm','nuggetizer'):\n"
                      "    try: print(p, m.version(p))\n"
                      "    except Exception: print(p, '-')"])
say("checkout .venv: " + " | ".join(out.split("\n")))
own_tp = CHECKOUT / "third_party"
for name in ("deepscholar-bench", "dr-tulu"):
    d = own_tp / name
    if (d / ".git").exists():
        c, o, e = run(["git", "-C", str(d), "rev-parse", "HEAD"])
        say(f"  third_party/{name} at {o.strip()}")


# ---------------------------------------------------------------- D. OpenAlex
section("D. OpenAlex quota (this checkout's key)")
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
        say(f"headers: { {k: v for k, v in r.headers.items() if re.search(r'rate|limit|credit|remain|reset|cost', k, re.I)} }")
except Exception as e:
    say(f"OpenAlex check failed: {type(e).__name__}: {e}")

out_file = os.environ.get("V5_ROOTS_FILE")
if out_file:
    Path(out_file).write_text("\n".join(sorted(roots)) + ("\n" if roots else ""))
say(f"\nreadable roots for locate.py: {sorted(roots)}")
say("probe done")
