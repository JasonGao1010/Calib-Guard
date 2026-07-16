#!/usr/bin/env bash
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
cd "$repo"

git_dir=$(git rev-parse --git-dir)
exec 9>"$git_dir/calibguard-sync.lock"
if ! flock -n 9; then
  echo "Another CalibGuard sync is already running." >&2
  exit 1
fi

message=${1:-"Sync latest workspace state"}

git add -A
if ! git diff --cached --quiet; then
  git commit -m "$message"
fi

branch=$(git branch --show-current)
if [[ -z "$branch" ]]; then
  echo "Refusing to push from a detached HEAD." >&2
  exit 1
fi

git push origin "$branch"
