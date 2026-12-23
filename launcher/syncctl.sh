#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep kda.judge.wandb_sync running for one experiment (every cell under <cells_root>).
#
#   launcher/syncctl.sh start  <cells_root> [duration_s]   # detached loop (every 300 s); stops
#                                                         # itself after duration_s when given
#   launcher/syncctl.sh stop   <cells_root>                # stop the loop, then one final --once flush
#   launcher/syncctl.sh status <cells_root>
#
# W&B credentials and target come from this checkout's .envs/.wandb_env (read by kda.judge.wandb_sync);
# the run group is the cells_root name. The syncer log, its state file and wandb's local files live in <cells_root>/.judge/.
set -euo pipefail

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_here/.." && pwd)"
PY="$ROOT/.venv/bin/python"

cmd="${1:-}"; root="${2:-}"
[[ -n "$cmd" && -n "$root" ]] || { sed -n '4,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
root="$(realpath -m "$root")"
j="$root/.judge"
mkdir -p "$j"
cd "$j"
sync=("$PY" -u -m kda.judge.wandb_sync --ledger "$j/ledger.csv" --cells-root "$root")

alive() { local f="$1"; [[ -f "$f" ]] && kill -0 "$(cat "$f")" 2>/dev/null; }

case "$cmd" in
  start)
    if alive wandb_sync.pid; then echo "syncer already running (pid $(cat wandb_sync.pid))"; else
      setsid nohup "${sync[@]}" --interval 300 >> wandb_sync.log 2>&1 < /dev/null &
      echo $! > wandb_sync.pid
      sleep 2; alive wandb_sync.pid || { echo "syncctl: syncer exited; see $j/wandb_sync.log" >&2; exit 1; }
      echo "syncer started (pid $(cat wandb_sync.pid))"
    fi
    if [[ -n "${3:-}" ]] && ! alive wandb_sync_stopper.pid; then
      # The pid file goes before `stop` runs, so stop does not kill the group running it.
      setsid nohup bash -c "sleep $3; rm -f '$j/wandb_sync_stopper.pid'; bash '$_here/syncctl.sh' stop '$root' >> '$j/wandb_sync.log' 2>&1" \
        > /dev/null 2>&1 < /dev/null &
      echo $! > wandb_sync_stopper.pid
      echo "syncer stop scheduled at $(date -u -d "+$3 seconds" +%Y-%m-%dT%H:%M:%SZ) UTC"
    fi
    ;;
  stop)
    echo "syncctl stop: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if alive wandb_sync_stopper.pid; then kill -TERM -- "-$(cat wandb_sync_stopper.pid)" 2>/dev/null || true; fi
    rm -f wandb_sync_stopper.pid
    if alive wandb_sync.pid; then
      pid="$(cat wandb_sync.pid)"; kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
      kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
      echo "syncer stopped (pid $pid)"
    fi
    rm -f wandb_sync.pid
    "${sync[@]}" --once >> wandb_sync.log 2>&1
    echo "final sync done"
    ;;
  status)
    echo "syncer: $(alive wandb_sync.pid && echo "running (pid $(cat wandb_sync.pid))" || echo "not running")"
    tail -n 7 wandb_sync.log 2>/dev/null || true
    ;;
  *) sed -n '4,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
