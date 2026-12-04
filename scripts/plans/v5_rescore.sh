# Rescore the summary-retained (v5) DeepScholar-Bench reports with both open-weight judges, using
# the frozen scorer of the other Table 1 rows (the v4 suite's code folder, identical to 2816e7b;
# checked by request 043). One GPU job per judge (scripts/v5/score_judge.sbatch), one after the
# other. Each scores all seven metrics on all 63 rows for two arms:
#   facet_mot_v5 - the missing nugget-coverage and document-importance cells, and the already
#                  reported metrics again as a check;
#   facet_mot_v4 - the "Ours" row, as a fidelity check of this scoring setup.
# scripts/v5/report_scores.py copies each summary, digests and filtered logs here.
# Restartable: a judge whose score folder holds a finished summary is not rerun, and a judge job
# still queued or running from an earlier attempt is waited for, not resubmitted. If the
# watcher's own time runs low, the plan stops waiting and leaves the judge job to a later request.
# A job counts as finished only when sacct gives it a final state; while Slurm cannot be reached
# the plan keeps waiting, and it never submits a judge job unless squeue answered (044 stopped
# early because the Slurm controller was unreachable and squeue printed nothing).
# Set DS_V5_OUT in the request to the request's own cluster/runs folder.

source scripts/common.sh   # .env: OPENALEX_API_KEY reaches the judge jobs through the environment
OUT="${DS_V5_OUT:-cluster/runs/044-v5-rescore}"
mkdir -p "$OUT"
export V5R="${V5R:-/nfs/roberts/scratch/cpsc4880/$(id -un)/v5-rescore}"
export V5_CODE=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-facet-mot-v4/code
export V5_OUTPUT_ROOT="$V5R/dsbench_63"
export V5_CACHE="$V5R/openalex-citation-cache.sqlite"
export V5_ARMS="facet_mot_v5 facet_mot_v4"
export V5_OUT="$OUT"
if [ ! -f "$V5_CACHE" ] || [ ! -d "$V5_OUTPUT_ROOT/runs/facet_mot_v5" ] || [ ! -d "$V5_OUTPUT_ROOT/runs/facet_mot_v4" ]; then
  log "scratch copy from request 043 missing under $V5R"
  exit 1
fi
mkdir -p "$V5R/scores"

# The judge jobs start vLLM with the teammate's env interpreter (score_judge.sbatch). Check here,
# before asking for a GPU, that this account can run that interpreter and see the vLLM package.
VLLM_BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
if ! vver=$("$VLLM_BIN/python3.12" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1); then
  log "cannot run the vLLM env interpreter: $vver"
  exit 1
fi
log "vLLM env interpreter runs; vllm $vver; launcher first line: $(head -1 "$VLLM_BIN/vllm")"

# Stop waiting an hour before the watcher job's own end, so it can commit and hand over.
WATCHER_END=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null | head -1 || true)
if [[ "$WATCHER_END" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}$ ]]; then
  DEADLINE=$(( $(date -d "$WATCHER_END" +%s) - 3600 ))
else
  DEADLINE=$(( $(date +%s) + 20 * 3600 ))
fi
log "watcher ends ${WATCHER_END:-unknown}; this plan stops waiting at $(date -d "@$DEADLINE" '+%m-%d %H:%M')"

ACTIVE="PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED|REQUEUE_HOLD|REQUEUE_FED"
job_active() {  # job_active <id>: true unless sacct gives the job a final state (an unreachable
  local st        # controller counts as "still active": the caller keeps waiting until DEADLINE)
  [ -n "$(squeue -h -j "$1" -o %T 2>/dev/null || true)" ] && return 0
  st=$(sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | tr -d ' ' || true)
  [[ "$st" =~ ^($ACTIVE)$ ]] && return 0
  [ -n "$st" ] && return 1
  log "no state for job $1 from squeue or sacct (Slurm unreachable?); still waiting"
  return 0
}
active_job_named() {  # active_job_named <name>: id of this account's queued or running job with that
  local id try    # name; exits the plan if Slurm cannot be asked, so it never submits a duplicate
  for try in $(seq 1 10); do
    if id=$(squeue -h -u "$(id -un)" -n "$1" -o %i 2>/dev/null); then
      [ -z "$id" ] && id=$(sacct -u "$(id -un)" -X -n -P -S now-3days --name="$1" -o JobID,State 2>/dev/null \
        | awk -F'|' -v a="^($ACTIVE)" '$2 ~ a {print $1}' | tail -1 || true)
      echo "$id" | head -1
      return 0
    fi
    sleep 60
  done
  log "squeue failed 10 times (Slurm unreachable?); not submitting anything, queue this plan again later" >&2
  exit 0
}

finished() {  # finished <score folder>: its summary.json exists and the scoring loop ended
  .venv/bin/python -c 'import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if s.get("status") in ("completed", "completed_with_failures") else 1)' "$1/summary.json" 2>/dev/null
}

for pair in "llama AtlaAI/Selene-1-Mini-Llama-3.1-8B" "mistral mistralai/Mistral-Small-24B-Instruct-2501"; do
  tag=${pair%% *}
  model=${pair#* }
  score="$V5R/scores/score-$tag"
  name="v5-judge-$tag"
  job=""
  if finished "$score"; then
    log "$tag: a finished summary is already in $score"
  else
    job=$(active_job_named "$name")
    if [ -n "$job" ]; then
      log "$tag: judge job $job from an earlier attempt is still in the queue; waiting for it"
    else
      if [ -e "$score" ]; then   # an unfinished earlier attempt: keep it aside, start clean
        stamp=$(date +%s)
        mv "$score" "$score.partial-$stamp"
        [ -e "$score.openalex-failures.jsonl" ] && mv "$score.openalex-failures.jsonl" "$score.partial-$stamp.openalex-failures.jsonl"
      fi
      job=$(submit V5_SCORE_OUTPUT="$score" DS_JUDGE_MODEL="$model" \
        sbatch --parsable --job-name="$name" scripts/v5/score_judge.sbatch)
    fi
    while job_active "$job"; do
      if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        log "$tag: judge job $job is still $(sacct -j "$job" -X -n -o State | head -1 | tr -d ' '); the watcher's time is short, so this plan stops here"
        log "queue this plan again to collect it (it waits for the job instead of resubmitting)"
        exit 0
      fi
      sleep 120
    done
    log "job $job: $(sacct -j "$job" -X -n -o State,Elapsed,NodeList | head -1 | tr -s ' ')"
  fi
  if [ -n "$job" ]; then
    logs="logs/$name-$job.log logs/$name-vllm-$job.log"
  else
    logs=$(ls logs/"$name"-*.log 2>/dev/null | tr '\n' ' ' || true)
  fi
  # shellcheck disable=SC2086
  .venv/bin/python scripts/v5/report_scores.py "score-$tag" "$score" "$tag" $logs || log "report for $tag failed"
  if ! finished "$score"; then
    log "$tag: scoring did not finish; not starting the next judge"
    break
  fi
done
log "v5 rescore done"
