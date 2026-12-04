# Organization rescore (user-approved): Selene's organization scores did not reproduce when
# request 046 rescored "Ours" (0.868 -> 0.509), while Mistral's roughly did. This plan scores
# organization alone for all seven Table 1 systems, from the exact judge inputs the original suite
# judges saw (scripts/v5/org_prep.py), under both judges:
#   prefix caching on (as in the original judge jobs): 3 sessions, a fresh server each, with the
#     systems in a different order each time;
#   prefix caching off: 2 sessions, in the first two orders.
# One GPU job per judge and caching setting (scripts/v5/org_judge.sbatch); then
# scripts/v5/org_report.py compares every session with the original scores.
# Restartable: finished sessions are skipped, and judge jobs still queued or running are waited for.
source scripts/common.sh
OUT="${DS_ORG_OUT:-cluster/runs/049-org-rescore}"   # requests may only set DS_* variables
mkdir -p "$OUT"
export ORG_OUT="$OUT"
export ORG_ROOT="${ORG_ROOT:-/nfs/roberts/scratch/cpsc4880/$(id -un)/org-rescore}"
export V5_CODE=/nfs/roberts/scratch/cpsc4880/cpsc4880_hyx2/qwen35-facet-mot-v4/code
mkdir -p "$ORG_ROOT/scores" logs

VLLM_BIN=/nfs/roberts/project/cpsc4880/cpsc4880_hyx2/ycrc_conda/envs/mot-vllm/bin
if ! vver=$("$VLLM_BIN/python3.12" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1); then
  log "cannot run the vLLM env interpreter: $vver"; exit 1
fi
au="$("$VLLM_BIN/python3.12" -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])' 2>/dev/null)/engine/arg_utils.py"
log "vllm $vver; in arg_utils.py: $(grep -c 'BooleanOptionalAction' "$au" 2>/dev/null || echo 0) BooleanOptionalAction uses, $(grep -c 'enable_prefix_caching' "$au" 2>/dev/null || echo 0) enable_prefix_caching mentions"

log "copying the original judge inputs"
.venv/bin/python scripts/v5/org_prep.py || { log "input preparation failed"; exit 1; }

O1=deepscholar,simple,facet_mot,facet_mot_v2,facet_mot_v3,facet_mot_v4,facet_mot_v5
O2=facet_mot_v5,facet_mot_v4,facet_mot_v3,facet_mot_v2,facet_mot,simple,deepscholar
O3=facet_mot_v4,deepscholar,facet_mot_v5,simple,facet_mot_v3,facet_mot,facet_mot_v2

WATCHER_END=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null | head -1 || true)
if [[ "$WATCHER_END" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}$ ]]; then
  DEADLINE=$(( $(date -d "$WATCHER_END" +%s) - 3600 ))
else
  DEADLINE=$(( $(date +%s) + 20 * 3600 ))
fi
log "watcher ends ${WATCHER_END:-unknown}; this plan stops waiting at $(date -d "@$DEADLINE" '+%m-%d %H:%M')"

ACTIVE="PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED|REQUEUE_HOLD|REQUEUE_FED"
job_active() {  # true unless sacct gives the job a final state (unreachable Slurm: keep waiting)
  local st
  [ -n "$(squeue -h -j "$1" -o %T 2>/dev/null || true)" ] && return 0
  st=$(sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | tr -d ' ' || true)
  [[ "$st" =~ ^($ACTIVE)$ ]] && return 0
  [ -n "$st" ] && return 1
  log "no state for job $1 from squeue or sacct (Slurm unreachable?); still waiting"
  return 0
}
active_job_named() {  # id of this account's queued or running job with that name; exits if Slurm is unreachable
  local id try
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

JOBS=()
for spec in "llama AtlaAI/Selene-1-Mini-Llama-3.1-8B" "mistral mistralai/Mistral-Small-24B-Instruct-2501"; do
  tag=${spec%% *}; model=${spec#* }
  for cache in on off; do
    if [ "$cache" = on ]; then sessions="$tag-c1=$O1 $tag-c2=$O2 $tag-c3=$O3"; else sessions="$tag-n1=$O1 $tag-n2=$O2"; fi
    name="org-judge-$tag-$cache"
    job=$(active_job_named "$name")
    if [ -n "$job" ]; then
      log "$name: job $job from an earlier attempt is still queued or running; waiting for it"
    else
      job=$(submit ORG_TAG="$tag" ORG_CACHE="$cache" ORG_SESSIONS="$sessions" DS_JUDGE_MODEL="$model" \
        sbatch --parsable --job-name="$name" scripts/v5/org_judge.sbatch)
    fi
    JOBS+=("$name:$job")
  done
done

for nj in "${JOBS[@]}"; do
  name=${nj%%:*}; job=${nj#*:}
  while job_active "$job"; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      log "$name: job $job still $(sacct -j "$job" -X -n -o State | head -1 | tr -d ' '); the watcher's time is short, so this plan stops here"
      log "queue this plan again to collect the results (it waits for running jobs instead of resubmitting)"
      exit 0
    fi
    sleep 120
  done
  log "$name job $job: $(sacct -j "$job" -X -n -o State,Elapsed,NodeList | head -1 | tr -s ' ')"
  if [ -f "logs/$name-$job.log" ]; then
    cp "logs/$name-$job.log" "$OUT/"
    grep -h "session" "logs/$name-$job.log" | sed 's/^/    /' || true
  fi
  for f in logs/"$name"-"$job"-*.score.log; do
    [ -f "$f" ] || continue
    echo "    $(basename "$f"): $(grep -c . "$f") lines, $(grep -ciE 'traceback|error' "$f") lines mention an error"
    grep -iE 'traceback|error' "$f" | head -3 | cut -c1-300 | sed 's/^/      /' || true
  done
  for f in logs/"$name"-vllm-"$job"-*.log; do
    [ -f "$f" ] && echo "    $(basename "$f"): $(grep -o 'enable_prefix_caching=[A-Za-z]*' "$f" | head -1)"
  done
done
ORG_LOGS=logs .venv/bin/python scripts/v5/org_report.py || log "report failed"
log "organization rescore done"
