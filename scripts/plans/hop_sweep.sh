# Citation-hop depth sweep (matched-300k-hop-v1), as a plan for scripts/slurm/driver.sbatch.
#
# Regenerates all seven arms of releases/matched-300k-hop-v1-* on the v3 development question
# (deepscholar, simple, mot, mot_no_specialization, and mot_hop at max depth 1, 2, 3), one
# GPU job per arm through the audited scripts/slurm/deepscholar_comparison.sbatch. It then
# scores every answer with the four local judges through scripts/slurm/deepscholar_quality.sbatch
# and writes results/retained-matched-300k-hop-v1/ plus reports/citation-hop-depth-sweep-results.md.
# Rerunning the plan skips arms and judges that already completed.
#
# From the repo root on a Bouchet login node, with the same paths the v1-v3 runs used:
#
#   git fetch origin claude/tender-gauss-iel9s5 && git checkout claude/tender-gauss-iel9s5
#   DS_MODEL_SNAPSHOT=<.../snapshots/b968826d9c46dd6066d109eabc6255188de91218> \
#   DS_VLLM_BIN=<vLLM 0.19.1 env>/bin \
#   PLAN=scripts/plans/hop_sweep.sh sbatch scripts/slurm/driver.sbatch
#
# Optional: DS_TOKENIZER (default: tokenizer.json in the snapshot), DS_JUDGE_CACHE (Hugging Face
# cache for judge weights; default $MOT_DATA/hf-judges), HOP_SWEEP_ARMS / HOP_SWEEP_JUDGES to run
# a subset, HOP_SWEEP_PUSH=1 to commit and push the summary at the end. S2_API_KEY comes from .env.

SWEEP=matched-300k-hop-v1
ARMS="${HOP_SWEEP_ARMS:-deepscholar simple mot mot_no_specialization mot_hop_d1 mot_hop_d2 mot_hop_d3}"
JUDGES="${HOP_SWEEP_JUDGES:-Qwen/Qwen3-8B microsoft/phi-4 AtlaAI/Selene-1-Mini-Llama-3.1-8B mistralai/Mistral-Small-24B-Instruct-2501}"
RESEARCHQA_REVISION=87cdd81df0c5ea96de293859233e8e64dac3d168

[ -f scripts/local.sh ] && source scripts/local.sh
if [ -f .env ]; then set -a; source .env; set +a; fi
: "${DS_MODEL_SNAPSHOT:?Set DS_MODEL_SNAPSHOT to the cached Qwen3-8B snapshot directory}"
: "${DS_VLLM_BIN:?Set DS_VLLM_BIN to the bin directory of the vLLM 0.19.1 environment}"
: "${S2_API_KEY:?Citation hops need S2_API_KEY (put it in .env)}"
export DS_ROOT="$PWD" DS_TOKENIZER="${DS_TOKENIZER:-$DS_MODEL_SNAPSHOT/tokenizer.json}"
export DS_MODEL_SNAPSHOT DS_VLLM_BIN S2_API_KEY DS_AUTHORIZE_LIVE=yes DS_AUTHORIZE_JUDGE=yes
export HF_HUB_DISABLE_TELEMETRY=1
PY="$DS_ROOT/.venv/bin/python"
OUT="results/$SWEEP"
JOBS="$OUT/jobs.jsonl"
QROOT="$OUT/quality-root"
JUDGE_CACHE="${DS_JUDGE_CACHE:-${MOT_DATA:-$HOME/project/cpsc4880}/hf-judges}"
mkdir -p "$OUT" logs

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
  for path in "$1"-a*; do [[ "$path" =~ -a([0-9]+)$ ]] && (( BASH_REMATCH[1] > n )) && n=${BASH_REMATCH[1]}; done
  echo $((n + 1))
}
completed() { "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$1" 2>/dev/null; }
done_already() { local p; for p in "$1"-a*/"$2"; do completed "$p" && return 0; done; return 1; }

# 1. Generation: one job per arm; one retry after a cooldown if a provider refused.
for arm in $ARMS; do
  done_already "$OUT/$arm" outcome.json && { log "$arm already completed"; continue; }
  for try in 1 2; do
    n=$(next_attempt "$OUT/$arm")
    dest="$OUT/$arm-a$n"
    id=$(submit DS_BUNDLE="releases/$SWEEP-$arm" DS_OUTPUT="$dest" \
      sbatch --parsable scripts/slurm/deepscholar_comparison.sbatch)
    wait_done "$id"
    record generate "$arm" "$n" "$id" "$dest"
    if [ -f "$dest/outcome.json" ] && completed "$dest/outcome.json"; then
      "$PY" -c 'import sys; from pathlib import Path
from experiments.deepscholar_baseline.exports import export
export(Path(sys.argv[1]), Path(sys.argv[2]))' "$dest" "$dest-export"
      break
    fi
    log "$arm attempt $n did not complete ($(state_of "$id"))"
    if [ "$try" = 1 ] && grep -q '"fatal": "Provider unavailable' "$dest/resources.json" 2>/dev/null; then
      sleep "${HOP_SWEEP_COOLDOWN:-900}"   # provider cooldown before the single retry
    else
      break
    fi
  done
done

# 2. Judge root: the pinned scorer, the one approved rubric row and every completed answer.
if [ ! -f "$QROOT/quality-status.json" ]; then
  # DR Tulu's loader (scripts/setup/download_models.sh) saves the pinned split here.
  RUBRIC=third_party/dr-tulu/agent/evaluation/research_qa_eval/data/valid.json
  [ -f "$RUBRIC" ] || RUBRIC=$("$PY" -c 'import sys; from huggingface_hub import hf_hub_download as d
print(d("realliyifei/ResearchQA", "valid.json", repo_type="dataset", revision=sys.argv[1]))' "$RESEARCHQA_REVISION")
  EXPORTS=()
  for arm in $ARMS; do
    for e in "$OUT/$arm"-a*-export; do [ -f "$e/outputs.jsonl" ] && EXPORTS+=(--export "$arm=$e"); done
  done
  [ ${#EXPORTS[@]} -gt 0 ] || { log "no completed answers to judge"; exit 1; }
  "$PY" -m experiments.deepscholar_quality.build_root \
    --scorer-dir third_party/dr-tulu/agent/evaluation/research_qa_eval --rubric "$RUBRIC" \
    "${EXPORTS[@]}" --output "$QROOT"
  # The pinned scorer imports `retry`; the judge sbatch puts $QROOT/dependencies on PYTHONPATH.
  if command -v uv >/dev/null; then uv pip install --python "$PY" --target "$QROOT/dependencies" retry==0.9.2
  else "$DS_VLLM_BIN/python" -m pip install --quiet --target "$QROOT/dependencies" retry==0.9.2; fi
  log "judge root built: $(grep -o '"rubric_matches_recorded_runs": [a-z]*' "$QROOT/quality-status.json")"
fi

# 3. Judges, one GPU job each. Weights are fetched here (the judge job runs offline).
for model in $JUDGES; do
  slug="${model//\//__}"
  done_already "$OUT/score-$slug" summary.json && { log "$model already scored"; continue; }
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

# 4. Aggregate numbers only (no answers or traces) into the committed results folder.
"$PY" -m experiments.deepscholar_quality.summarize_sweep --sweep-dir "$OUT" --jobs "$JOBS" \
  --output "results/retained-$SWEEP" --report reports/citation-hop-depth-sweep-results.md
if [ "${HOP_SWEEP_PUSH:-}" = 1 ]; then
  git add "results/retained-$SWEEP" reports/citation-hop-depth-sweep-results.md
  git commit -m "Record the citation-hop depth sweep results ($SWEEP)" && \
    GIT_TERMINAL_PROMPT=0 git push origin HEAD || log "commit/push failed; push results/retained-$SWEEP by hand"
fi
