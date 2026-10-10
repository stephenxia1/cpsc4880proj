#!/bin/bash
# Clone the upstream code we build on, each at the commit this repo was written against.
# Usage: bash scripts/setup/fetch_third_party.sh   (from the repo root; safe to re-run)
#
# Run it on Linux (the cluster), not Windows: deepscholar-bench has file names Windows
# cannot check out.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${MOT_THIRD_PARTY:-$ROOT/third_party}"
mkdir -p "$DEST"

# name|url|commit
REPOS=(
  "dr-tulu|https://github.com/rlresearch/dr-tulu.git|9d7b0371c085e9311ddec483ed39768c0bd9fe99"
  "deepscholar-bench|https://github.com/guestrin-lab/deepscholar-bench.git|c95413b3b2f3255b461b90d0ce650f685ae2d1ff"
  "DeepResearch-Bench-II|https://github.com/imlrz/DeepResearch-Bench-II.git|b38f360603db9531b102aef8c166cedb8509b6f6"
  "ResearchQA|https://github.com/realliyifei/ResearchQA.git|747a9a1330f097a0e20672240cb47e3cf02500ae"
)

: > "$DEST/PINS"
for entry in "${REPOS[@]}"; do
  IFS='|' read -r name url commit <<< "$entry"
  if [ ! -d "$DEST/$name/.git" ]; then
    git clone --quiet "$url" "$DEST/$name"
  fi
  git -C "$DEST/$name" fetch --quiet origin "$commit" 2>/dev/null || git -C "$DEST/$name" fetch --quiet origin
  git -C "$DEST/$name" checkout --quiet "$commit"
  echo "$name $commit" | tee -a "$DEST/PINS"
done
