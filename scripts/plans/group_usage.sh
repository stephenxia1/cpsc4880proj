# Storage use on Bouchet for the cpsc4880 group, per user: size and file count (no GPU).
# YCRC's getquota prints each fileset's group quota with a per-user breakdown.
log "running as $(id -un); groups: $(id -Gn)"
if command -v getquota >/dev/null 2>&1; then
  getquota 2>&1 || log "getquota exited with an error"
  log "getquota options:"
  getquota -h 2>&1 | head -40 || true
else
  log "getquota is not on PATH here: $PATH"
fi
log "group usage done"
