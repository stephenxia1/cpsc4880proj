#!/bin/bash
#SBATCH --job-name=cpsc4880-watcher
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
#
# Runs cluster requests pushed to this checkout's branch, so a session without cluster access
# can start plans and read their results back from GitHub.
#
#   Request: commit cluster/requests/<id>.env containing PLAN=scripts/plans/<plan>.sh and,
#            optionally, HOP_SWEEP_*=... / DS_*=... settings (nothing else is accepted).
#   Result:  the plan runs exactly as under scripts/slurm/driver.sbatch; afterwards this job
#            commits results/, reports/ and cluster/runs/<id>/ (result.json and plan.log) to the
#            branch and pushes. While it runs, a snapshot (status.json, log-tail.txt,
#            squeue.txt) is force-pushed to the branch `watcher-status`.
#   Cancel:  commit cluster/cancel/<id> (stops the plan and its submitted jobs).
#   Stop:    commit cluster/STOP, or scancel this job.
#
# It waits while a hand-submitted mot-driver job is queued, so two plans never race, and it
# hands over to a fresh copy of itself (--dependency=singleton) before the 24-hour limit.
# Anyone who can push to the branch can start jobs under this account.
#
# One-time setup, from the checkout on a login node:
#   git config --global credential.helper store && git pull   # saves a repo-scoped token
#   mkdir -p logs && sbatch scripts/slurm/watcher.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export GIT_TERMINAL_PROMPT=0
export USER="${USER:-$(id -un)}"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
POLL=${WATCHER_POLL_SECONDS:-300}
STATUS_EVERY=${WATCHER_STATUS_SECONDS:-600}
HEARTBEAT=${WATCHER_HEARTBEAT_SECONDS:-3600}
LIMIT=${WATCHER_LIMIT_SECONDS:-$((22 * 3600))}         # hand over after this long
NEED=${WATCHER_MIN_REMAINING_SECONDS:-$((6 * 3600))}   # time a request must have left
START=$(date +%s)
JOB="${SLURM_JOB_ID:-local}"
PY3=python3; [ -x .venv/bin/python ] && PY3=.venv/bin/python   # system python3 may be old
mkdir -p logs logs/watcher-state

log() { echo "$(date '+%m-%d %H:%M') $*"; }
git_id() {  # git with a neutral identity when none is configured
  if [ -n "$(git config user.email)" ]; then git "$@"
  else git -c user.name="Bouchet watcher" -c user.email="watcher@bouchet.invalid" "$@"; fi
}
sync_push() {  # integrate the remote branch, then push; retries a few times
  local try
  for try in 1 2 3; do
    git pull -q --rebase origin "$BRANCH" && git -c push.negotiate=false push -q origin "HEAD:$BRANCH" && return 0
    git rebase --abort 2>/dev/null
    sleep $((try * 20))
  done
  log "push failed; will retry later"
  return 1
}
LAST_STATE="" LAST_STATUS=0
publish_status() {  # publish_status <state> [request id] [log file]
  local state="$1" id="${2:-}" logf="${3:-}" tmp tree commit
  tmp=$(mktemp -d)
  "$PY3" - "$state" "$id" "$JOB" "$(git rev-parse HEAD)" "$(( $(date +%s) - START ))" > "$tmp/status.json" <<'PY'
import datetime, json, sys
state, rid, job, head, up = sys.argv[1:]
print(json.dumps({"state": state, "request": rid or None, "watcher_job": job, "checkout_head": head,
                  "uptime_seconds": int(up), "updated": datetime.datetime.now(datetime.timezone.utc).isoformat()},
                 indent=2))
PY
  if [ -n "$logf" ] && [ -f "$logf" ]; then tail -n 120 "$logf" > "$tmp/log-tail.txt"; else : > "$tmp/log-tail.txt"; fi
  squeue --me > "$tmp/squeue.txt" 2>&1
  tree=$(for f in status.json log-tail.txt squeue.txt; do
    printf '100644 blob %s\t%s\n' "$(git hash-object -w "$tmp/$f")" "$f"; done | git mktree)
  commit=$(git_id commit-tree "$tree" -m "watcher $JOB: $state${id:+ $id}")
  git -c push.negotiate=false push -q -f origin "$commit:refs/heads/watcher-status" || log "status push failed"
  rm -rf "$tmp"
  LAST_STATE="$state" LAST_STATUS=$(date +%s)
}
handover() {
  log "handing over to a fresh watcher"
  sbatch --dependency=singleton scripts/slurm/watcher.sbatch
  publish_status "handing-over"
  exit 0
}
validate() {  # prints shell-quoted assignments for a request file, or fails with a reason
  "$PY3" - "$1" <<'PY'
import os, re, shlex, sys
allowed = re.compile(r"(HOP_SWEEP_[A-Z0-9_]+|DS_[A-Z0-9_]+)")
safe = re.compile(r"[A-Za-z0-9_./:@,=+ -]*")
plan, out = None, []
for n, line in enumerate(open(sys.argv[1], encoding="utf-8"), 1):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    key, sep, value = line.partition("=")
    key, value = key.strip(), value.strip()
    if not sep:
        sys.exit(f"line {n}: expected KEY=VALUE")
    if key == "PLAN":
        if not re.fullmatch(r"scripts/plans/[A-Za-z0-9_.-]+\.sh", value) or not os.path.isfile(value):
            sys.exit("PLAN must name an existing file in scripts/plans/")
        plan = value
    elif allowed.fullmatch(key) and safe.fullmatch(value):
        out.append(f"{key}={shlex.quote(value)}")
    else:
        sys.exit(f"line {n}: {key} is not an accepted setting")
if not plan:
    sys.exit("PLAN is missing")
print("\n".join([f"PLAN={shlex.quote(plan)}", *out]))
PY
}
pending() {  # first request without a result, in name order
  local f id
  for f in cluster/requests/*.env; do
    [ -f "$f" ] || continue
    id=$(basename "$f" .env)
    [ -f "cluster/runs/$id/result.json" ] || [ -f "logs/watcher-state/$id.done" ] || { echo "$id"; return; }
  done
}
finish() {  # finish <id> <exit code> <state> [reason]
  local id="$1" code="$2" state="$3" reason="${4:-}" dir="cluster/runs/$1"
  mkdir -p "$dir"
  [ -f "logs/watcher-$id.log" ] && cp "logs/watcher-$id.log" "$dir/plan.log"
  "$PY3" - "$id" "$code" "$state" "$reason" "$JOB" "$(git rev-parse HEAD)" > "$dir/result.json" <<'PY'
import datetime, json, sys
rid, code, state, reason, job, head = sys.argv[1:]
print(json.dumps({"request": rid, "state": state, "exit_code": int(code), "reason": reason or None,
                  "watcher_job": job, "ran_at_commit": head,
                  "finished": datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2))
PY
  touch "logs/watcher-state/$id.done"
  git add -A results reports "$dir" 2>/dev/null
  git_id commit -q -m "Watcher: request $id $state (exit $code)

Ran on Bouchet by watcher job $JOB." || true
  sync_push
  log "request $id $state (exit $code)"
}
run_request() {
  local id="$1" logf="logs/watcher-$1.log" settings pid code waited=0 cancelled=""
  if ! settings=$(validate "cluster/requests/$id.env" 2>&1); then
    log "request $id rejected: $settings"
    : > "$logf"; echo "rejected: $settings" > "$logf"
    finish "$id" 2 rejected "$settings"
    return
  fi
  log "running request $id"
  publish_status running "$id" "$logf"
  setsid bash -c 'set -a; eval "$1"; set +a; exec bash scripts/slurm/driver.sbatch' _ "$settings" > "$logf" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 15
    waited=$((waited + 15))
    if [ "$waited" -ge "$STATUS_EVERY" ]; then
      waited=0
      if git fetch -q origin "$BRANCH" && git cat-file -e "FETCH_HEAD:cluster/cancel/$id" 2>/dev/null; then
        log "request $id cancelled"
        cancelled=yes
        kill -- "-$pid" 2>/dev/null
        grep -o 'submitted [0-9]*' "$logf" | awk '{print $2}' | xargs -r scancel 2>/dev/null
      fi
      publish_status running "$id" "$logf"
    fi
  done
  wait "$pid"; code=$?
  if [ -n "$cancelled" ]; then finish "$id" "$code" cancelled
  elif [ "$code" = 0 ]; then finish "$id" 0 completed
  else finish "$id" "$code" failed; fi
  publish_status idle "$id" "$logf"
}

log "watcher $JOB on branch $BRANCH"
# Only one watcher per account: if an older one is running, leave it in charge.
for other in $(squeue -h -u "$USER" -n cpsc4880-watcher -t RUNNING -o %i 2>/dev/null); do
  if [ "$other" != "$JOB" ] && [[ "$other" =~ ^[0-9]+$ ]] && [[ "$JOB" =~ ^[0-9]+$ ]] && [ "$other" -lt "$JOB" ]; then
    log "older watcher $other is running; exiting"
    exit 0
  fi
done
publish_status started
while true; do
  [ $(( $(date +%s) - START )) -ge "$LIMIT" ] && handover
  if [ -n "$(git log --oneline "origin/$BRANCH..HEAD" 2>/dev/null)" ]; then sync_push; fi
  git pull -q --ff-only origin "$BRANCH" || log "pull failed; retrying next poll"
  if [ -f cluster/STOP ]; then
    log "cluster/STOP found; exiting without handover"
    publish_status stopped
    exit 0
  fi
  next=$(pending)
  if [ -n "$next" ]; then
    # The selftest submits nothing, so it need not wait for a hand-submitted driver.
    if ! grep -qx 'PLAN=scripts/plans/selftest.sh' "cluster/requests/$next.env" \
        && [ -n "$(squeue -h -u "$USER" -n mot-driver -o %i 2>/dev/null)" ]; then
      [ "$LAST_STATE" = waiting ] || { log "request $next waits for a hand-submitted mot-driver"; publish_status waiting "$next"; }
    elif [ $(( LIMIT - ($(date +%s) - START) )) -lt "$NEED" ]; then
      handover
    else
      run_request "$next"
      continue
    fi
  elif [ "$LAST_STATE" != idle ] || [ $(( $(date +%s) - LAST_STATUS )) -ge "$HEARTBEAT" ]; then
    publish_status idle
  fi
  sleep "$POLL"
done
