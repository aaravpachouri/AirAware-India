#!/usr/bin/env bash
# Push the current HEAD to main, rebasing over concurrent bot commits (several workflows write to main).
# Our generated files win a conflict: each workflow owns its own output files.
set -uo pipefail
for attempt in 1 2 3 4 5 6; do
  if git push origin HEAD:main; then exit 0; fi
  git pull --rebase -X theirs origin main || git rebase --abort
  sleep $((attempt * 5))
done
echo "::error::Could not push to main after 6 attempts."
exit 1
