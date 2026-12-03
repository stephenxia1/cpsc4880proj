# Second v5 probe (no GPU). The teammate's top directories are traverse-only, so this probes
# exact paths: the work directories and suite paths their DeepScholar-Bench jobs recorded in
# Slurm accounting, the paths their committed scripts name, and the group's shared space
# (scripts/v5/probe_paths.py). Any directory it can read is then summarized by
# scripts/v5/locate.py. Also lists this account's own weights, judges, environments and the
# OpenAlex quota. Read-only; prints names, counts and JSON fields only, never keys.

source scripts/common.sh   # MOT_DATA and .env (the OpenAlex key stays in the environment)
ROOTS_FILE=$(mktemp)
V5_ROOTS_FILE="$ROOTS_FILE" .venv/bin/python scripts/v5/probe_paths.py || log "path probe failed"
if [ -s "$ROOTS_FILE" ]; then
  V5_LOCATE_ROOTS_FILE="$ROOTS_FILE" .venv/bin/python scripts/v5/locate.py || log "locate failed"
else
  log "no readable roots to summarize"
fi
rm -f "$ROOTS_FILE"

log "this account's conda environments"
conda_init
conda env list 2>&1 | grep -v '^#' || true
for env in "$MOT_VLLM_ENV" "$MOT_DEEPSCHOLAR_ENV"; do
  dir=$(conda env list | awk -v e="$env" '$1 == e {print $NF}')
  [ -n "$dir" ] || continue
  echo "$env: $("$dir/bin/python" -c 'import importlib.metadata as m, sys
out = [sys.version.split()[0]]
for p in ("vllm", "torch", "transformers", "lotus-ai", "flashinfer-python"):
    try: out.append(f"{p} {m.version(p)}")
    except Exception: out.append(f"{p} -")
print(", ".join(out))' 2>&1 | tail -1)"
done
log "v5 path probe done"
