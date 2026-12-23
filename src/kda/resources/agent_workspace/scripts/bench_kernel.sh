#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sanctioned benchmark runner — reads task configuration from dataset/task/task.toml.
#
#   scripts/bench_kernel.sh <kernel_file.py> [--fast]
#
# Full mode (default) scrubs every BENCH_* knob so recorded numbers always use
# the complete workload set and default timing config, and fails on any
# workload failure. --fast runs the task's dev subset with reduced iterations
# for quick iteration; fast rows are recorded with mode=fast and never count
# toward acceptance.
#
# Runs need a GPU: submit through the broker, e.g.
#   gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
DATASET="$PWD/dataset"
TASK_TOML="$DATASET/task/task.toml"
[[ -f "$TASK_TOML" ]] || { echo "missing task config: $TASK_TOML" >&2; exit 2; }

# Parse task metadata via stdlib tomllib (Python 3.12+).
IFS=$'\t' read -r TASK_NAME RUNNER ENTRY < <(
  "$PYTHON" -c '
import sys, tomllib
from pathlib import Path
d = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(d["name"], d["eval"]["runner"], d["eval"]["entry"], sep="\t")
' "$TASK_TOML"
)

MODE="full"
POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
    # Only the submit helper requests reuse. A cache miss runs the usual fast benchmark.
    --fast|--submit-check) MODE="fast" ;;
    --*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) POSITIONAL+=("$arg") ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ne 1 ]]; then
  echo "usage: bench_kernel.sh <kernel_file.py> [--fast]" >&2
  exit 2
fi
KERNEL_FILE="$(realpath "${POSITIONAL[0]}")"
[[ -f "$KERNEL_FILE" ]] || { echo "kernel file not found: $KERNEL_FILE" >&2; exit 2; }

# Recorded runs always start from a scrubbed BENCH_* environment.
for var in $(compgen -e); do
  [[ "$var" == BENCH_* ]] && unset "$var"
done

mkdir -p bench_results
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
export BENCH_REPO_ROOT="$DATASET"
export BENCH_OUTPUT_JSONL="$PWD/bench_results/${TASK_NAME}_${MODE}_${STAMP}.jsonl"
export BENCH_INPUT_SECRET="$(od -An -N8 -tx8 /dev/urandom | tr -d ' ')"
export PYTHONPATH="${DATASET}${PYTHONPATH:+:${PYTHONPATH}}"

FAST_ARGS=()
[[ "$MODE" == "fast" ]] && FAST_ARGS=(--fast)

status=0
case "$RUNNER" in
  script)
    "$PYTHON" -u "$DATASET/task/$ENTRY" --candidate "$KERNEL_FILE" "${FAST_ARGS[@]}" || status=$?
    ;;
  trace)
    "$PYTHON" -u -m kda.harness.trace_judge \
      --config "$DATASET/task/$ENTRY" --candidate "$KERNEL_FILE" "${FAST_ARGS[@]}" || status=$?
    ;;
  *)
    echo "unsupported eval.runner in task.toml: $RUNNER" >&2
    exit 2
    ;;
esac

# In-docker recording is ADVISORY only; the authoritative record comes from the
# out-of-docker judge. Preserve a benchmark's semantic-error output instead of
# replacing it with a recorder traceback when the rejected run emitted no JSONL.
if [[ -f "$BENCH_OUTPUT_JSONL" ]]; then
  if ! "$PYTHON" scripts/bench_record.py record \
    --kernel "$TASK_NAME" --mode "$MODE" --kernel-file "$KERNEL_FILE" \
    --jsonl "$BENCH_OUTPUT_JSONL"; then
    status=1
  fi
elif [[ "$status" -eq 0 ]]; then
  echo "benchmark produced no result JSONL" >&2
  status=1
fi
exit "$status"
