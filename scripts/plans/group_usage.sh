# Storage use on Bouchet for the cpsc4880 group, per user: size and file count (no GPU).
# YCRC's getquota: -g <group> gives the full per-member breakdown for each fileset.
log "running as $(id -un); groups: $(id -Gn)"
if command -v getquota >/dev/null 2>&1; then
  getquota -g cpsc4880 2>&1 || log "getquota -g exited with an error"
else
  log "getquota is not on PATH here: $PATH"
fi
log "group usage done"
