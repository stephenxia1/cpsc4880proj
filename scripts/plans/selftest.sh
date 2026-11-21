# Watcher round-trip check (no GPU): proves a pushed request runs on Bouchet and its log comes
# back. Run as a plan for scripts/slurm/driver.sbatch or via cluster/requests/<id>.env.

log "selftest on $(hostname) at $(git rev-parse --short HEAD) as ${USER:-$(id -un)}"
log "partitions: $(sinfo -h -o %P 2>/dev/null | tr '\n' ' ')"
log "queue: $(squeue --me -h 2>/dev/null | wc -l) job(s)"
[ -x .venv/bin/python ] && log "harness: $(.venv/bin/python --version 2>&1)" || log "harness .venv missing"
[ -n "${HOP_SWEEP_SELFTEST_NOTE:-}" ] && log "note: $HOP_SWEEP_SELFTEST_NOTE"
log "selftest done"
