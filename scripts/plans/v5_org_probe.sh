# Organization probe (no GPU, read-only). Rescoring "Ours" (facet_mot_v4) under Selene gave
# organization 0.509 against the suite judge's 0.868, while the other five metrics matched exactly.
# scripts/v5/org_probe.py prints each Table 1 suite's judge-server version and arguments, the
# per-row organization values, and a file-by-file comparison of the original v4 Selene score
# folder with this account's rescore folder.
source scripts/common.sh
export V5R="${V5R:-/nfs/roberts/scratch/cpsc4880/$(id -un)/v5-rescore}"
.venv/bin/python scripts/v5/org_probe.py || log "organization probe failed"
