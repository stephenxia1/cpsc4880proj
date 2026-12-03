# Collect the summary-retained (v5) DeepScholar-Bench run into the repository (no GPU).
# scripts/v5/collect.py copies, redacted, into cluster/runs/042-v5-collect/: the v5 code
# (files differing from commit 2816e7b, plus the diff), the v5 generation/gate logs and the
# judges' printed summaries, and each found suite's release.json, stage and score summaries
# (v5 and the other rows of Table 1, for checking how their numbers were aggregated).
# Read-only on the teammate's side.

source scripts/common.sh
OUT=cluster/runs/042-v5-collect
mkdir -p "$OUT"
HET_TREE=$(mktemp -d)
git fetch -q origin deepscholar-mot-het || log "fetch of deepscholar-mot-het failed"
if git archive 2816e7b | tar -x -C "$HET_TREE"; then
  V5_OUT="$OUT" V5_HET_TREE="$HET_TREE" .venv/bin/python scripts/v5/collect.py || log "collect failed"
else
  log "could not extract commit 2816e7b"
fi
rm -rf "$HET_TREE"
du -sh "$OUT" || true
log "v5 collect done"
