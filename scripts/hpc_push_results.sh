#!/bin/bash
# Push finished RL run results from the cluster clone straight to origin,
# replacing the manual rsync-to-Mac hop. Mac side then just `git pull`.
#
# Usage:
#   bash scripts/hpc_push_results.sh <run_id> [run_id ...]
#
# SAFETY RULES (v2 — v1 lost armc_cot's only-copy results to a blind clean):
#   - NEVER runs git clean. If a pull collides, it stops and shows you what
#     is untracked instead of deleting anything.
#   - Checks whether there is anything to push BEFORE touching the repo;
#     a no-op invocation does nothing at all.
#   - Refuses runs whose manifest is missing or finished != true.
#   - Stages ONLY data/exp_rl1/<run_id>/ — never git add -A.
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
BRANCH=$(git rev-parse --abbrev-ref HEAD)

# ---- pass 1: validate and figure out whether there is anything to push ----
to_push=()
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
  to_push+=("${run_id}")
done
if [ ${#to_push[@]} -eq 0 ]; then
  echo "nothing to push — repo untouched"
  exit 0
fi

# ---- pass 2: sync with origin, WITHOUT deleting anything ----
git fetch origin
LOCAL=$(git rev-parse HEAD)
REMOTE=$(git rev-parse "origin/${BRANCH}" 2>/dev/null || echo "$LOCAL")
if [ "$LOCAL" != "$REMOTE" ]; then
  # is anything locally modified (tracked files)? rebase would refuse or, on
  # untracked duplicates, overwrite — either way we stop and show, not clean.
  # the parity gate rewrites parity_report.json on every run — a living
  # artifact with no per-run data, so always discard its local modification
  # rather than blocking every push on it. Any OTHER modification still stops
  # the script.
  if [ -n "$(git status --porcelain --untracked-files=no         -- data/exp_rl1/parity/parity_report.json)" ]; then
    echo "discarding regenerable local mod: data/exp_rl1/parity/parity_report.json"
    git restore data/exp_rl1/parity/parity_report.json
  fi
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "FATAL: you have local modifications to tracked files:" >&2
    git status --short --untracked-files=no >&2
    echo "Resolve them first (e.g. commit, or 'git stash push -m <tag> <paths>')," >&2
    echo "then re-run this script. Nothing was deleted." >&2
    exit 1
  fi
  git pull --rebase origin "$BRANCH" || {
    echo "FATAL: rebase failed (likely untracked-file collisions with origin)." >&2
    echo "Run 'git status --short' and send the output to the Mac agent before" >&2
    echo "deleting anything. Nothing was deleted by this script." >&2
    exit 1
  }
fi

# ---- pass 3: stage, commit, push ----
for run_id in "${to_push[@]}"; do
  d="data/exp_rl1/${run_id}"
  cfg=$(python3 -c "import json;print(json.load(open('${d}/run_manifest.json')).get('config_hash'))")
  git add "$d"
  git commit -m "run results: ${run_id} (config ${cfg})" \
    -m "Pushed from the cluster by hpc_push_results.sh.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
  echo "staged ${run_id} (config ${cfg})"
done

git push origin "$BRANCH"
echo "pushed — Mac side: git pull"
