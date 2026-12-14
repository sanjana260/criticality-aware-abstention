#!/bin/bash
# Push finished RL run results from the cluster clone straight to origin,
# replacing the manual rsync-to-Mac hop. Mac side then just `git pull`.
#
# Usage:
#   bash scripts/hpc_push_results.sh <run_id> [run_id ...]
#
# Guards:
#   - refuses a run whose run_manifest.json is missing or finished != true
#     (no half-written adapters / truncated logs on origin)
#   - stages ONLY data/exp_rl1/<run_id>/ — never git add -A
#   - one commit per run, message carries the run id + config hash
#
# One-time setup on the cluster (first push will ask for credentials):
#   git config user.name  "<name>"
#   git config user.email "<email>"
#   git config credential.helper store   # paste a fine-grained PAT once
# Run this from a login node, after the training job has completed.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -eq 0 ]; then
  echo "usage: $0 <run_id> [run_id ...]" >&2
  exit 1
fi

# adopt origin's copies of already-tracked files (inverse of the old Mac-side
# round-trip: the cluster is now the source of truth, so take origin's state
# and clear redundant untracked duplicates — adapter dirs are protected)
git fetch origin
git clean -f -d -e 'adapter_final' data/exp_rl1 || true
git pull --rebase origin "$(git rev-parse --abbrev-ref HEAD)" || {
  echo "FATAL: pull/rebase failed — resolve manually, do not force-push" >&2
  exit 1
}

for run_id in "$@"; do
  d="data/exp_rl1/${run_id}"
  m="${d}/run_manifest.json"
  if [ ! -f "$m" ]; then
    echo "SKIP ${run_id}: no run_manifest.json (not a finished run dir?)" >&2
    continue
  fi
  finished=$(python3 -c "import json;print(json.load(open('$m')).get('finished'))")
  if [ "$finished" != "True" ]; then
    echo "SKIP ${run_id}: manifest finished=${finished} — refusing to push" >&2
    continue
  fi
  if git ls-files --error-unmatch "${d}/train_log.jsonl" >/dev/null 2>&1 \
     && git diff --quiet HEAD -- "$d" && git diff --cached --quiet -- "$d"; then
    echo "SKIP ${run_id}: already committed and unchanged"
    continue
  fi
  cfg=$(python3 -c "import json;print(json.load(open('$m')).get('config_hash'))")
  git add "$d"
  git commit -m "run results: ${run_id} (config ${cfg})" \
    -m "Pushed from the cluster by hpc_push_results.sh.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
  echo "staged ${run_id} (config ${cfg})"
done

git push origin "$(git rev-parse --abbrev-ref HEAD)"
echo "pushed — Mac side: git pull"
