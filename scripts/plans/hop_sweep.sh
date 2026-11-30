# Citation-hop depth sweep (matched-300k-hop-v2), as a plan for scripts/slurm/driver.sbatch.
#
# Regenerates all seven arms of releases/matched-300k-hop-v2-* on the v3 development question
# (deepscholar, simple, mot, mot_no_specialization, and mot_hop at max depth 1, 2, 3), one
# GPU job per arm through the audited scripts/slurm/deepscholar_comparison.sbatch. It then
# scores every answer with the four local judges through scripts/slurm/deepscholar_quality.sbatch
# and writes results/retained-matched-300k-hop-v2/ plus reports/citation-hop-depth-sweep-results.md.
# Rerunning the plan skips arms and judges that already completed.
#
# From the repo checkout on a Bouchet login node (the one with .env and scripts/local.sh):
#
#   git fetch origin claude/tender-gauss-iel9s5 && git checkout claude/tender-gauss-iel9s5
#   HOP_SWEEP_PUSH=1 PLAN=scripts/plans/hop_sweep.sh sbatch --mem=8G --cpus-per-task=2 scripts/slurm/driver.sbatch
#
# Prerequisites are found or prepared on the driver's CPU node: the pinned third_party code
# (scripts/setup/fetch_third_party.sh), the vLLM 0.19.1 env (conda env mot-vllm, as built by
# scripts/setup/create_envs.sh), the harness's own Python 3.12 .venv from the lock, and the
# pinned Qwen3-8B snapshot in $HF_HOME. Override with DS_VLLM_BIN, DS_MODEL_SNAPSHOT,
# DS_TOKENIZER. Optional: DS_JUDGE_CACHE (judge weights; default $MOT_DATA/hf-judges),
# HOP_SWEEP_ARMS / HOP_SWEEP_JUDGES for a subset, HOP_SWEEP_REPLICATES=N to run every arm N
# times from its one bundle (runs <arm>_r1..<arm>_rN, interleaved r1 of every arm first),
# HOP_SWEEP_GROUNDING_JUDGES for the citation-grounding judges (empty: none),
# HOP_SWEEP_ARXIV_WAIT_MINUTES for the arXiv health gate's budget per request (default 240),
# HOP_SWEEP_GENERATE_ONLY=1 to stop after generation (status and harness events only, no judges),
# HOP_SWEEP_PUSH=1 to commit and push the summary at the end. S2_API_KEY comes from .env; HOP_SWEEP_UNKEYED_S2=1 runs the citation
# lookups without it (outcome.json records citation_graph_keyed either way).

SWEEP="${HOP_SWEEP_ID:-matched-300k-hop-v2}"
ARMS="${HOP_SWEEP_ARMS:-deepscholar simple mot mot_no_specialization mot_hop_d1 mot_hop_d2 mot_hop_d3}"
REPLICATES="${HOP_SWEEP_REPLICATES:-1}"
[[ "$REPLICATES" =~ ^[1-9]$ ]] || { echo "HOP_SWEEP_REPLICATES must be 1-9"; exit 1; }
RUNS=""   # run name -> bundle arm: <arm> alone, or <arm>_r<K> for replicate K
for k in $(seq 1 "$REPLICATES"); do
  for arm in $ARMS; do RUNS+="$([ "$REPLICATES" = 1 ] && echo "$arm" || echo "${arm}_r$k") "; done
done
arm_of() { [ "$REPLICATES" = 1 ] && echo "$1" || echo "${1%_r*}"; }
JUDGES="${HOP_SWEEP_JUDGES:-Qwen/Qwen3-8B microsoft/phi-4 AtlaAI/Selene-1-Mini-Llama-3.1-8B mistralai/Mistral-Small-24B-Instruct-2501}"
# Citation-grounding judges (experiments/deepscholar_quality/grounding.py); set empty to skip.
GROUNDING="${HOP_SWEEP_GROUNDING_JUDGES-mistralai/Mistral-Small-24B-Instruct-2501 microsoft/phi-4}"
RESEARCHQA_REVISION=87cdd81df0c5ea96de293859233e8e64dac3d168
QWEN_REVISION=b968826d9c46dd6066d109eabc6255188de91218

source scripts/common.sh   # MOT_DATA, HF_HOME, conda helpers, and .env (S2_API_KEY)
# A fresh clone lacks the gitignored scripts/local.sh that points MOT_DATA at project space.
[ -d "$MOT_DATA" ] || { log "MOT_DATA=$MOT_DATA does not exist; copy scripts/local.sh from your setup"; exit 1; }
if [ "${HOP_SWEEP_UNKEYED_S2:-}" = 1 ]; then
  # Empty, not unset: the harness imports mot.env, whose load_dotenv() would otherwise
  # restore the key from .env inside every job.
  export S2_API_KEY= DS_ALLOW_UNKEYED_S2=yes
else
  : "${S2_API_KEY:?Citation hops need S2_API_KEY in .env (or HOP_SWEEP_UNKEYED_S2=1)}"
fi
export DS_ROOT="$PWD" HF_HUB_DISABLE_TELEMETRY=1
PY="$DS_ROOT/.venv/bin/python"
OUT="results/$SWEEP"
JOBS="$OUT/jobs.jsonl"
QROOT="$OUT/quality-root"
JUDGE_CACHE="${DS_JUDGE_CACHE:-$MOT_DATA/hf-judges}"
mkdir -p "$OUT" logs

# 0. Prerequisites.
bash scripts/setup/fetch_third_party.sh >/dev/null   # pinned upstream code; safe to re-run
if [ -z "${DS_VLLM_BIN:-}" ]; then
  conda_init
  env_dir=$(conda env list | awk -v e="$MOT_VLLM_ENV" '$1 == e {print $NF}')
  [ -n "$env_dir" ] || { log "conda env $MOT_VLLM_ENV not found; run scripts/setup/create_envs.sh or set DS_VLLM_BIN"; exit 1; }
  DS_VLLM_BIN="$env_dir/bin"
fi
"$DS_VLLM_BIN/python" -c 'import importlib.metadata as m, sys; v = m.version("vllm"); sys.exit(v != "0.19.1" and f"vLLM {v}, need 0.19.1")'
if [ ! -x "$PY" ]; then
  log "building the harness .venv from the lock (Python 3.12 from the vLLM env)"
  "$DS_VLLM_BIN/python" -m venv .bootstrap
  .bootstrap/bin/python -m pip install --quiet uv==0.12.5
  .bootstrap/bin/uv venv --python "$DS_VLLM_BIN/python" .venv
  .bootstrap/bin/uv pip sync --python "$PY" experiments/deepscholar_baseline/requirements-linux.lock
fi
"$PY" -c 'from experiments.deepscholar_baseline.environment import lock_path, verify_environment
verify_environment(lock_path())'
if [ -z "${DS_MODEL_SNAPSHOT:-}" ]; then
  DS_MODEL_SNAPSHOT=$("$PY" -c 'import sys; from huggingface_hub import snapshot_download as s
print(s("Qwen/Qwen3-8B", revision=sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt"]))' "$QWEN_REVISION" | tail -1)
fi
export DS_MODEL_SNAPSHOT DS_VLLM_BIN S2_API_KEY DS_AUTHORIZE_LIVE=yes DS_AUTHORIZE_JUDGE=yes
export DS_TOKENIZER="${DS_TOKENIZER:-$DS_MODEL_SNAPSHOT/tokenizer.json}"
log "vLLM $DS_VLLM_BIN; model $DS_MODEL_SNAPSHOT; harness $PY"
# One citation-graph request with this run's credentials, so the log shows how Semantic
# Scholar answers before any GPU time is spent (the runs retry 429s, then stop).
"$PY" -c 'import os, httpx
key = os.environ.get("S2_API_KEY")
r = httpx.get("https://api.semanticscholar.org/graph/v1/paper/arXiv:1706.03762/references",
              params={"fields": "externalIds", "limit": 5}, headers={"x-api-key": key} if key else {}, timeout=30)
mode = "keyed" if key else "unkeyed"
print(f"Semantic Scholar check ({mode}): HTTP {r.status_code}")' || true

# Fail before any GPU job if this checkout does not match the frozen bundles.
for arm in $ARMS; do
  "$PY" -W ignore -m experiments.deepscholar_baseline.launch check --bundle "releases/$SWEEP-$arm" >/dev/null
done
log "bundles verified at $(git rev-parse --short HEAD)"

state_of() { sacct -j "$1" -X -n -o State | head -1 | tr -d ' '; }
record() {  # record <kind> <name> <attempt> <job id> <output>
  "$PY" -c 'import json, subprocess, sys
kind, name, attempt, job, out = sys.argv[1:]
fields = subprocess.run(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State,Elapsed,NodeList"],
                        capture_output=True, text=True).stdout.strip().split("\n")[0].split("|")
fields += [""] * (3 - len(fields))
print(json.dumps({"kind": kind, "name": name, "attempt": int(attempt), "job_id": job, "output": out,
                  "state": fields[0], "elapsed": fields[1], "node": fields[2]}))' "$@" >> "$JOBS"
}
next_attempt() {  # next_attempt <prefix>: 1 + the highest existing -a<N>
  local n=0 path
  # Count side files too (<arm>-a1.provider-preflight.json survives a job that failed early).
  for path in "$1"-a*; do [[ "$path" =~ -a([0-9]+)($|\.) ]] && (( BASH_REMATCH[1] > n )) && n=${BASH_REMATCH[1]}; done
  echo $((n + 1))
}
completed() { "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1" 2>/dev/null; }
done_already() { local p; for p in "$1"-a*/"$2"; do completed "$p" && return 0; done; return 1; }

# arXiv health gate. arXiv's API sometimes refuses all searches for a while ("Rate exceeded.",
# a server-capacity limit, not our pace). Before each generation job on the arXiv corpus, this
# CPU node checks with one search and, while arXiv refuses, waits and checks again, so a refusal
# spends neither a run's attempts nor GPU time. The budget is shared by the whole request; when
# it runs out the plan stops (exit 3) and re-queuing the request continues where it stopped.
ARXIV_WAIT_LEFT=$(( ${HOP_SWEEP_ARXIV_WAIT_MINUTES:-240} * 60 ))
ARXIV_CHECK_EVERY=${HOP_SWEEP_ARXIV_CHECK_SECONDS:-120}
arxiv_ok() {  # one uncached search; prints the status
  "$PY" -c 'import os, sys, time, httpx
url = os.environ.get("HOP_SWEEP_ARXIV_HEALTH_URL", "https://export.arxiv.org/api/query")
try:
    r = httpx.get(url, timeout=45, params={"search_query": "all:neural", "start": int(time.time()) % 97,
                                           "max_results": 1})
    print(f"HTTP {r.status_code}")
    sys.exit(0 if r.status_code == 200 else 1)
except httpx.HTTPError as exc:
    print(type(exc).__name__)
    sys.exit(1)'
}
corpus_of() {
  "$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get("corpus", "arxiv"))' "releases/$SWEEP-$1/config.yaml"
}
wait_for_arxiv() {
  local waited=0 status
  while ! status=$(arxiv_ok); do
    if [ "$ARXIV_WAIT_LEFT" -le 0 ]; then
      log "arXiv still refusing searches ($status) and the arXiv wait budget is used up; stopping. Re-queue to continue."
      exit 3
    fi
    if [ "$waited" -eq 0 ]; then
      log "arXiv refuses searches ($status); waiting, checking every ${ARXIV_CHECK_EVERY}s (${ARXIV_WAIT_LEFT}s of budget left)"
    fi
    sleep "$ARXIV_CHECK_EVERY"
    waited=$((waited + ARXIV_CHECK_EVERY))
    ARXIV_WAIT_LEFT=$((ARXIV_WAIT_LEFT - ARXIV_CHECK_EVERY))
  done
  if [ "$waited" -gt 0 ]; then log "arXiv answers searches again after ${waited}s"; fi
  return 0
}

# 1. Generation: one job per run; one retry after a cooldown if a provider refused.
for run in $RUNS; do
  arm=$(arm_of "$run")
  done_already "$OUT/$run" outcome.json && { log "$run already completed"; continue; }
  for try in 1 2; do
    if [ "$(corpus_of "$arm")" = arxiv ]; then wait_for_arxiv; fi
    n=$(next_attempt "$OUT/$run")
    dest="$OUT/$run-a$n"
    id=$(submit DS_BUNDLE="releases/$SWEEP-$arm" DS_OUTPUT="$dest" \
      sbatch --parsable scripts/slurm/deepscholar_comparison.sbatch)
    wait_done "$id"
    record generate "$run" "$n" "$id" "$dest"
    if [ -f "$dest/outcome.json" ] && completed "$dest/outcome.json"; then
      "$PY" -c 'import sys; from pathlib import Path
from experiments.deepscholar_baseline.exports import export
export(Path(sys.argv[1]), Path(sys.argv[2]))' "$dest" "$dest-export"
      break
    fi
    log "$run attempt $n did not complete ($(state_of "$id"))"
    # Why, in this log (the watcher pushes it): the run's error, else the job log's tail.
    if [ -f "$dest/outcome.json" ]; then
      "$PY" -c 'import json, sys; print("    error:", json.load(open(sys.argv[1])).get("error"))' "$dest/outcome.json"
    else
      tail -n 15 "logs/deepscholar-matched-$id.log" 2>/dev/null | sed 's/^/    | /'
    fi
    # One retry after a cooldown when a provider refused, or when the job ended before any
    # generation (no outcome.json: for example the provider preflight was refused).
    if [ "$try" = 1 ] && { [ ! -f "$dest/outcome.json" ] \
        || grep -q '"fatal": "Provider unavailable' "$dest/resources.json" 2>/dev/null; }; then
      sleep "${HOP_SWEEP_COOLDOWN:-900}"   # provider cooldown before the single retry
    else
      break
    fi
  done
done

# Generation only (HOP_SWEEP_GENERATE_ONLY=1): report each run's status and harness events, no
# judges. Used to check harness fixes without seeing any score. Prints no answer text.
if [ "${HOP_SWEEP_GENERATE_ONLY:-}" = 1 ]; then
  "$PY" - "$OUT" $RUNS <<'PY'
import json, sys
from pathlib import Path
out, runs = Path(sys.argv[1]), sys.argv[2:]
for run in runs:
    for d in sorted(out.glob(f"{run}-a*")):
        if not (d / "outcome.json").exists():
            continue
        o = json.loads((d / "outcome.json").read_text())
        audit = json.loads((d / "profile-metrics.json").read_text()).get("comparison_audit", []) \
            if (d / "profile-metrics.json").exists() else []
        stats = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
        res = json.loads((d / "resources.json").read_text()) if (d / "resources.json").exists() else {}
        print(f"  {d.name}: {o['status']} | error {o.get('error')!r:.90} | sources {o.get('source_count')}"
              f" | tokens {res.get('reported_tokens')} | acquisitions {res.get('acquisition_queries')}")
        for a in audit:
            if "retry" in a or a.get("relevance_filter"):
                print(f"    {json.dumps(a)}")
        if stats.get("relevance_filter_fallback"):
            print(f"    filter fallback: {stats['relevance_filter_fallback']}")
PY
  log "generation only: no judges"
  exit 0
fi

# 2. Judge root: the pinned scorer, the one approved rubric row and every completed answer.
# A rerun that completes more runs supersedes the old root, and judges whose newest score does
# not cover exactly the current runs score again (the summary reads each judge's newest score).
EXPORTS=() JUDGED=""
for run in $RUNS; do
  for e in "$OUT/$run"-a*-export; do [ -f "$e/outputs.jsonl" ] && { EXPORTS+=(--export "$run=$e"); JUDGED+="$run "; }; done
done
covers() {  # covers <score prefix>: a completed summary scores exactly the current runs
  local p
  for p in "$1"-a*/summary.json; do
    [ -f "$p" ] && "$PY" -c 'import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(s.get("status") != "completed" or sorted(s.get("arms", {})) != sorted(sys.argv[2].split()))' "$p" "$JUDGED" && return 0
  done
  return 1
}
if [ -f "$QROOT/quality-status.json" ] && ! "$PY" -c 'import json, sys
sys.exit(json.load(open(sys.argv[1]))["arm_order"] != sys.argv[2].split())' "$QROOT/quality-status.json" "$JUDGED"; then
  n=1; while [ -e "$QROOT-superseded-$n" ]; do n=$((n + 1)); done
  mv "$QROOT" "$QROOT-superseded-$n"
  log "completed runs changed; judge root moved to $QROOT-superseded-$n and rebuilt"
fi
if [ ! -f "$QROOT/quality-status.json" ]; then
  # DR Tulu's loader (scripts/setup/download_models.sh) saves the pinned split here.
  RUBRIC=third_party/dr-tulu/agent/evaluation/research_qa_eval/data/valid.json
  [ -f "$RUBRIC" ] || RUBRIC=$("$PY" -c 'import sys; from huggingface_hub import hf_hub_download as d
print(d("realliyifei/ResearchQA", "valid.json", repo_type="dataset", revision=sys.argv[1]))' "$RESEARCHQA_REVISION")
  [ ${#EXPORTS[@]} -gt 0 ] || { log "no completed answers to judge"; exit 1; }
  ORIGINAL_ID=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["original_id"])' \
    "releases/$SWEEP-$(echo $ARMS | cut -d" " -f1)/request.json")
  "$PY" -m experiments.deepscholar_quality.build_root \
    --scorer-dir third_party/dr-tulu/agent/evaluation/research_qa_eval --rubric "$RUBRIC" \
    "${EXPORTS[@]}" --output "$QROOT" --original-id "$ORIGINAL_ID"
  # The pinned scorer imports `retry`; the judge sbatch puts $QROOT/dependencies on PYTHONPATH.
  if command -v uv >/dev/null; then uv pip install --python "$PY" --target "$QROOT/dependencies" retry==0.9.2
  else "$DS_VLLM_BIN/python" -m pip install --quiet --target "$QROOT/dependencies" retry==0.9.2; fi
  log "judge root built: $(grep -o '"rubric_matches_recorded_runs": [a-z]*' "$QROOT/quality-status.json")"
fi

# 3. Judges, one GPU job each. Weights are fetched here (the judge job runs offline).
for model in $JUDGES; do
  slug="${model//\//__}"
  covers "$OUT/score-$slug" && { log "$model already scored"; continue; }
  extra=()
  if [ "$model" = "Qwen/Qwen3-8B" ]; then
    extra=(DS_JUDGE_SNAPSHOT="$DS_MODEL_SNAPSHOT")   # same pinned snapshot as generation
  else
    PYTHONPATH="$QROOT/dependencies:$DS_ROOT" "$PY" -m experiments.deepscholar_quality.phi4 prepare \
      --root "$QROOT" --cache "$JUDGE_CACHE" --model-name "$model"
  fi
  n=$(next_attempt "$OUT/score-$slug")
  dest="$OUT/score-$slug-a$n"
  id=$(submit DS_QUALITY_ROOT="$QROOT" DS_JUDGE_MODEL="$model" DS_QUALITY_OUTPUT="$dest" "${extra[@]}" \
    sbatch --parsable scripts/slurm/deepscholar_quality.sbatch)
  wait_done "$id"
  record judge "$model" "$n" "$id" "$dest"
done

# 3b. Citation grounding, one GPU job per judge, on the same judge root.
for model in $GROUNDING; do
  slug="${model//\//__}"
  covers "$OUT/grounding-$slug" && { log "$model grounding already scored"; continue; }
  extra=()
  if [ "$model" = "Qwen/Qwen3-8B" ]; then
    extra=(DS_JUDGE_SNAPSHOT="$DS_MODEL_SNAPSHOT")
  else
    PYTHONPATH="$QROOT/dependencies:$DS_ROOT" "$PY" -m experiments.deepscholar_quality.phi4 prepare \
      --root "$QROOT" --cache "$JUDGE_CACHE" --model-name "$model"
  fi
  n=$(next_attempt "$OUT/grounding-$slug")
  dest="$OUT/grounding-$slug-a$n"
  id=$(submit DS_QUALITY_ROOT="$QROOT" DS_JUDGE_MODEL="$model" DS_JUDGE_TASK=grounding \
    DS_QUALITY_OUTPUT="$dest" "${extra[@]}" sbatch --parsable scripts/slurm/deepscholar_quality.sbatch)
  wait_done "$id"
  record grounding "$model" "$n" "$id" "$dest"
done

# 4. Aggregate numbers only (no answers or traces) into the committed results folder.
# v2 kept its results table at reports/citation-hop-depth-sweep-results.md; later sweeps each
# get their own file so one sweep never overwrites another's.
REPORT=reports/citation-hop-depth-sweep-results.md
[ "$SWEEP" = matched-300k-hop-v2 ] || { mkdir -p reports/sweeps; REPORT="reports/sweeps/$SWEEP.md"; }
"$PY" -m experiments.deepscholar_quality.summarize_sweep --sweep-dir "$OUT" --jobs "$JOBS" \
  --output "results/retained-$SWEEP" --report "$REPORT" --runs "$RUNS"
if [ "${HOP_SWEEP_PUSH:-}" = 1 ]; then
  git add "results/retained-$SWEEP" "$REPORT"
  git commit -m "Record the citation-hop depth sweep results ($SWEEP)" && \
    GIT_TERMINAL_PROMPT=0 git push origin HEAD || log "commit/push failed; push results/retained-$SWEEP by hand"
fi
