#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The agent container's command (cellctl copies it to /workspace/.boot/agent-entry.sh).
#
# Use the image's Humanize runtime. Each cell keeps its own resumable sessions.
# launch.py reads the flow arguments from a private file and fences agent turns.
set -euo pipefail
# shellcheck disable=SC1091
source /workspace/.boot/run.env
: "${FLOW:?}" "${AGENTS:?}" "${BUDGET:?}"

py=/opt/humanize/venv/bin/python
if [[ ! -x "$py" ]] || ! cmp -s /workspace/.boot/humanize.rev /opt/humanize/revision; then
  expected=$(cat /workspace/.boot/humanize.rev 2>/dev/null || echo missing)
  installed=$(cat /opt/humanize/revision 2>/dev/null || echo missing)
  echo "Humanize mismatch (expected $expected, installed $installed). Rebuild kda and derived images such as kda:sglang." >&2
  exit 1
fi
if ! cmp -s /workspace/.boot/launch.py /opt/humanize/venv/lib/python3.13/site-packages/kda_fence.py; then
  echo "KDA agent isolation rules differ from this checkout. Rebuild kda and any derived agent images." >&2
  exit 1
fi
[[ "${1:-}" != --check-runtime ]] || exit 0

runs=/workspace/.runs
export XDG_RUNTIME_DIR="$runs/runtime"
install -d -m 700 "$XDG_RUNTIME_DIR"
export CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="${CLAUDE_CODE_DISABLE_BACKGROUND_TASKS:-0}"
# Keep imports out of the agent's repository, including during startup.
"$py" -P -c 'from importlib.metadata import version; print("humanize", version("hmz"))' >> "$runs/hmz-versions.txt"

cd /workspace/repo
# The task goes in by its path, never its text: hmz's argv would hold every command TASK.md
# quotes, and an agent's `pkill -f <one of them>` would stop the flow's own driver.
task="Read /workspace/TASK.md first and follow it."
read -ra agents <<< "$AGENTS"
params=(-p "$BUDGET")
[[ -z "${FLOW_PARAMS:-}" ]] || params+=(-p "$FLOW_PARAMS")
# hmz's command line, as the JSON file launch.py reads and deletes.
argv="$runs/.argv.json"
command_line() {
  "$py" -P -c 'import json, sys; json.dump(sys.argv[2:], open(sys.argv[1], "w"))' "$argv" \
    run -f "$FLOW" "${agents[@]}" "${params[@]}" "$@" --json -- "$task"
}
# Humanize picks a run up only when given --resume, and refuses the line (exit 2, before
# anything runs) when there is no run to pick up.
if [[ -s "$runs/hmz.jsonl" ]]; then
  command_line --resume
  status=0
  "$py" /workspace/.boot/launch.py "$argv" >> "$runs/hmz.jsonl" 2>> "$runs/hmz.stderr" || status=$?
  [[ $status -eq 2 ]] || exit "$status"
fi
command_line
exec "$py" /workspace/.boot/launch.py "$argv" >> "$runs/hmz.jsonl" 2>> "$runs/hmz.stderr"
