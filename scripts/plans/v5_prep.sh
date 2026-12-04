# Prepare rescoring the summary-retained (v5) DeepScholar-Bench run with the scorer that scored
# the other Table 1 rows (no GPU). scripts/v5/prep_rescore.py checks the v4 suite's frozen
# scorer code against commit 2816e7b, copies the v5 and v4 scorer inputs into our scratch
# ($V5R), re-exports the v5 reports and compares them with the originally scored exports,
# merges the suites' OpenAlex caches, counts the original failed lookups the merged cache
# answers, prints the document-importance evaluator, checks the six papers no suite completed,
# and reads our OpenAlex budget. Read-only on the teammate's side; prints no keys.

source scripts/common.sh   # .env (the OpenAlex key stays in the environment)
OUT=cluster/runs/043-v5-prep
mkdir -p "$OUT"
export V5R="/nfs/roberts/scratch/cpsc4880/$(id -un)/v5-rescore"
mkdir -p "$V5R"
HET_TREE=$(mktemp -d)
git fetch -q origin deepscholar-mot-het || log "fetch of deepscholar-mot-het failed"
if git archive 2816e7b | tar -x -C "$HET_TREE"; then
  V5_OUT="$OUT" V5_HET_TREE="$HET_TREE" .venv/bin/python scripts/v5/prep_rescore.py \
    || log "prep_rescore.py reported problems (exit $?)"
else
  log "could not extract commit 2816e7b"
fi
rm -rf "$HET_TREE"
log "our scratch copy:"
du -sh "$V5R" 2>&1 || true
ls -la "$V5R" 2>&1 || true
log "v5 prep done"
