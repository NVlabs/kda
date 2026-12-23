#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Commit real progress and submit the kernel to the authoritative judge,
# ONLY on a concrete trigger — the candidate artifact under solution/ differs
# from the last submission and a local advisory smoke check PASSED.
#
#   scripts/commit_and_submit.sh [<task>] <kernel_file.py> [-m "msg"] \
#       [--solution-dir solution] [--entrypoint solution/kernel.py] \
#       [--gpus COUNT] [--wait]
#
# Runs inside the agent container (uses `gpu-run --wait` for the smoke check and
# the shared .runs/judge transport the judge daemon watches).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
TASK_TOML="$PWD/dataset/task/task.toml"
[[ -f "$TASK_TOML" ]] || { echo "missing task config: $TASK_TOML" >&2; exit 2; }

IFS=$'\t' read -r TASK_NAME DEFAULT_GPUS < <(
  "$PYTHON" -c '
import sys, tomllib
from pathlib import Path
d = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(d["name"], d.get("gpu_count", 1), sep="\t")
' "$TASK_TOML"
)

POSITIONAL=()
MSG=""
SOLUTION_DIR="solution"
ENTRYPOINT=""
GPUS="$DEFAULT_GPUS"
WAIT_FLAG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--message)   MSG="$2"; shift 2;;
    --solution-dir) SOLUTION_DIR="$2"; shift 2;;
    --entrypoint)   ENTRYPOINT="$2"; shift 2;;
    --gpus)         GPUS="$2"; shift 2;;
    --wait)         WAIT_FLAG="--wait"; shift;;
    --*) echo "unknown arg: $1" >&2; exit 2;;
    *) POSITIONAL+=("$1"); shift;;
  esac
done

case "${#POSITIONAL[@]}" in
  1)
    KERNEL="$TASK_NAME"
    KERNEL_FILE="${POSITIONAL[0]}"
    ;;
  2)
    if [[ "${POSITIONAL[0]}" != "$TASK_NAME" ]]; then
      echo "task mismatch: got '${POSITIONAL[0]}', workspace is staged for '$TASK_NAME'" >&2
      exit 2
    fi
    KERNEL="${POSITIONAL[0]}"
    KERNEL_FILE="${POSITIONAL[1]}"
    ;;
  *)
    echo "usage: commit_and_submit.sh [<task>] <kernel_file.py> [-m msg] [--wait]" >&2
    exit 2
    ;;
esac
[[ -n "$MSG" ]] || MSG="progress: ${KERNEL}"
[[ -n "$ENTRYPOINT" ]] || ENTRYPOINT="$KERNEL_FILE"

# One run at a time, so two runs cannot both submit the same work.
GIT_DIR="$(git rev-parse --git-dir)"
exec 9> "$GIT_DIR/kda-submit.lock"
if ! flock -n 9; then
  echo "[trigger] another commit_and_submit.sh is running; try again when it finishes" >&2
  exit 1
fi

# 1) Trigger gate: fire only when the artifact differs from the last submitted commit
#    (or, before any submission, from the workspace's first commit): work committed by
#    hand but never submitted still goes to the judge.
LAST="$GIT_DIR/kda-last-submitted"
BASE="$(cat "$LAST" 2>/dev/null || git rev-list --max-parents=0 HEAD | tail -n 1)"
if [[ -z "$(git status --porcelain -- "$SOLUTION_DIR")" ]] \
   && git diff --quiet "$BASE" HEAD -- "$SOLUTION_DIR" 2>/dev/null; then
  echo "[trigger] no change under ${SOLUTION_DIR}/ since the last submission; nothing to submit"
  exit 0
fi

# 2) Advisory smoke check must pass before we spend an authoritative evaluation.
echo "[trigger] running advisory smoke check (${KERNEL} --fast)..."
if ! gpu-run --wait --gpus "$GPUS" --timeout 1800 -- bash scripts/bench_kernel.sh "$KERNEL_FILE" --submit-check; then
  echo "[trigger] smoke check FAILED; not committing or submitting" >&2
  exit 1
fi

# 3) Commit the progress (one commit per real improvement) unless already committed.
if [[ -n "$(git status --porcelain -- "$SOLUTION_DIR")" ]]; then
  git add -A -- "$SOLUTION_DIR"
  git commit -q -m "$MSG"
  echo "[trigger] committed $(git rev-parse --short HEAD): ${MSG}"
fi

# 4) Submit to the out-of-docker judge (async by default, or blocking with --wait
#    or in dedicated single-GPU mode). Exit 2 means nothing was submitted, so the
#    commit is recorded as submitted only otherwise.
rc=0
python3 scripts/submit_kernel.py "$KERNEL" \
  --solution-dir "$SOLUTION_DIR" --entrypoint "$ENTRYPOINT" ${WAIT_FLAG:+"$WAIT_FLAG"} || rc=$?
[[ "$rc" -eq 2 ]] || git rev-parse HEAD > "$LAST"
exit "$rc"
