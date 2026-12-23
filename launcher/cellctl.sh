#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Control one containerized KDA experiment cell (staged by stage_cells.py) on this user's rootless
# docker daemon; the system's rootful daemon only when DOCKER_HOST names it. The checkout this
# script lives in supplies kda (its .venv), the judge (`python -m kda.judge`) and its flows
# (workflows).
#
#   launcher/cellctl.sh services <cell_dir>    # broker + judge only (for pre-launch checks)
#   launcher/cellctl.sh start  <cell_dir>      # broker + judge + agent container + stopper
#   launcher/cellctl.sh smoke  <cell_dir>      # start with no GPU: launcher/smoke's gpu-run and
#                                              # judge stand in for the broker and the judge
#   launcher/cellctl.sh stop   <cell_dir>      # everything, in reverse
#   launcher/cellctl.sh status <cell_dir>
#   launcher/cellctl.sh exec   <cell_dir> <cmd...>   # run a command inside a throwaway
#                                                    # agent-like container (tests, probes)
#
# The cell directory must hold cell.env (KEY=VALUE lines, written by stage_cells.py):
#   BACKEND=docker|dedicated|kcoral|slurm
#   GPU=0,1,...                   physical GPU allowlist (required on docker/dedicated; empty on
#                                 kcoral/slurm). Cells may share it: cards are leased exclusively
#                                 through the common lock directory
#   IMAGE=<task runtime image>    GPU jobs (docker broker) and judge evaluations
#   AGENT_IMAGE=<image>             defaults to the task runtime for bundled tasks
#   TASK_ID=<registered task id>
#   TASK_DIR=<path to task.toml dir>
#   JUDGE_TOKEN=<task>__<flow>__<agents>__<seed>, or an opaque token for a cell staged with --store
#   CELLS_ROOT=<cells_root>       the experiment root containing .judge and .skills
#   JUDGE_DIR=<dir>               the cell's judge state outside the agent workspace
#   AGENTS="-a ROLE=CLI/MODEL:EFFORT"  one or more role-named hmz agent specs
#   FLOW=<name or path>           /opt/kda-flows/<name> (copied into the cell's .boot)
#   DURATION_S=<seconds>          wall-clock limit enforced by the stopper
#   BUDGET=budget.duration=...,budget.output_tokens=...,budget.cost=...
#   FLOW_PARAMS='KEY=VALUE,...'   the flow's own params, a second `hmz run -p` (optional)
#   SKILLS=NAME,...               read-only skill snapshots in <cells_root>/.skills (optional)
#   NETWORK=<docker network>      the agent container's network (optional; default: the daemon's)
#   KCORAL_URL=<url>              remote KCoral server URL (when BACKEND=kcoral)
#   SLURM_CONFIG=<path>           Slurm JSON config file (when BACKEND=slurm)
#   REMOTE_DATASETS_DIR=<path>    remote datasets directory on KCoral/Slurm workers (optional)
# plus TASK.md, .claude/projects and repo/ from stage_cells.py.
# The cell lives at <cells_root>/<task>/<flow>/<agents>/<seed> (JUDGE_TOKEN is those four
# parts joined by "__"); the experiment's judges share <cells_root>/.judge/{ledger.csv,per_workload,accuracy}.
# The cell's judge keeps its state in <cells_root>/.judge/cells/<token>/{transport,work,judge.log,
# judge.pid}, which no container mounts where its agent can read it: the work directories hold the
# private workloads and their results. Only the cell's own transport directories reach the agent.
#
# Layout the agent container sees (HOME=/workspace = the cell):
#   /workspace/repo                    the kernel repository (cwd of hmz)
#   /workspace/.boot                   written at every start: agent-entry.sh (the container's
#                                         command), launch.py, run.env (what the flow runs with),
#                                         the flow, the hooks and gpu-run -- copies of this checkout's,
#                                         so no mount source names it; launch.py fences every agent
#                                         turn out of .boot, .runs, humanize's own directories
#                                         (.local/share/hmz, .local/state/hmz, .config/hmz) and
#                                         cell.env
#   /workspace/.runs/gpu.sock          broker socket (host process)
#   /workspace/repo/.runs/judge/{submissions,results}
#                                      -> host <cells_root>/.judge/cells/<token>/transport/
#                                         {submissions,results}/<token> (results read-only)
#                                         (inside the workdir: humanize lets an agent write only there)
#   /workspace/.claude                 the cell's own .claude: projects/ (its sessions and memory)
#                                         and an empty skills/ (no user-level skill of the host's)
#   /workspace/.claude/settings.json   -> <cell>/.claude/settings.json (read-only, written at every
#                                         start; syncClaudeAiSkills false: the account's claude.ai
#                                         skills are not downloaded; a SessionStart hook on
#                                         "compact": the skill listing again after a compaction)
#   /workspace/.codex/config.toml      written at every start: Codex's bundled system skills off
#   /opt/hooks                         -> .boot/hooks (read-only; the hook's script)
#   /workspace/.local/share/hmz/providers/<cli>/<NAME>
#                                      -> this checkout's .humanize/providers/<cli>/<NAME>, for each
#                                         account the cell's agents name (ROLE=claude@NAME/...,
#                                         codex@NAME/...), read-write: credentials only
#   /workspace/.claude/.credentials.json
#                                      -> the host's ~/.claude/.credentials.json, for a Claude role
#                                         that names no account (read-write); nothing else of ~/.claude
#   /workspace/.codex/auth.json        -> the host's ~/.codex/auth.json, for a Codex role that names
#                                         no account (read-write); nothing else of ~/.codex
#   /workspace/.gemini/antigravity-cli/antigravity-oauth-token
#                                      -> the host's file of that name, for an agy role that names no
#                                         account (read-write); nothing else of ~/.gemini
#   /usr/local/bin/gpu-run             -> .boot/gpu-run, this checkout's src/kda/resources/gpu-run
#                                         (read-only): the client always matches the broker
#   /workspace/repo/{.claude,.codex,.kimi-code}/skills/<name>
#                                      -> <cells_root>/.skills/<name> for each of SKILLS (read-only;
#                                         the broker mounts them at the same paths into every GPU job)
#   /workspace/repo/{dataset,baseline_kernels,scripts,pyproject.toml,uv.lock}
#                                      -> the same paths of the cell's repo (read-only: the benchmark
#                                         harness; the broker mounts them so into every GPU job too)
# A dedicated cell's container also holds its judge (see dedicated_args), and no gpu-run or broker:
#   /opt/kda-source                    this checkout's src, launcher/dedicated.py, the task with its
#                                         holdouts, the datasets (read-only; no agent turn reads it)
#   /judge                             the cell's judge state (cell/), the experiment's ledger.csv and
#                                         per_workload/ and accuracy/ (hidden from agent turns)
set -euo pipefail

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_here/.." && pwd)"
PY="$ROOT/.venv/bin/python"
# This user's rootless daemon. The system's rootful daemon is root on the host to whoever reaches
# it, so it is used only when DOCKER_HOST names it (DOCKER_HOST=unix:///var/run/docker.sock).
if [[ -z "${DOCKER_HOST:-}" ]]; then
  if [[ ! -S "/run/user/$(id -u)/docker.sock" ]]; then
    echo "cellctl: no rootless docker daemon for $(id -un): start it with 'systemctl --user start docker'" \
      "(set it up once with 'dockerd-rootless-setuptool.sh install'), or set" \
      "DOCKER_HOST=unix:///var/run/docker.sock to use the system's rootful daemon" >&2
    exit 1
  fi
  export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
fi
# A rootless daemon maps the container's root onto this user; a rootful one needs this user's own
# ids, or the cell fills with root-owned files. Not `docker info | grep -q`: under pipefail, a grep
# that quits at its match can kill docker with SIGPIPE, and the pipeline then fails.
if [[ "$(docker info --format '{{json .SecurityOptions}}' 2>/dev/null || true)" == *name=rootless* ]]; then
  as_user="0:0"
else
  as_user="$(id -u):$(id -g)"
fi
# kda.gpu_locks keys its lock directory on TMPDIR; every broker and judge must share one.
export TMPDIR=/tmp
# humanize fences an agent turn that a flow grants no network (Landlock, seccomp, and a loopback
# supervisor that takes descriptors with pidfd_getfd, which Docker's default seccomp profile
# allows only a container holding CAP_SYS_PTRACE). On a rootful daemon the agents run as this
# user's uid, which never holds the capability; on a rootless one, as a root that is this user.
# Either way it grants nothing on the host and only lets that call through.
fence_caps=(--cap-add SYS_PTRACE)

usage() { sed -n '6,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

cmd="${1:-}"; cell="${2:-}"
[[ -n "$cmd" && -n "$cell" ]] || usage
cell="$(realpath -m "$cell")"
[[ -f "$cell/cell.env" ]] || { echo "cellctl: $cell/cell.env missing" >&2; exit 1; }
# shellcheck disable=SC1091
source "$cell/cell.env"
backend="${BACKEND:?}"
case "$backend" in
  docker|dedicated|kcoral|slurm) ;;
  *) echo "cellctl: unknown backend $backend" >&2; exit 1 ;;
esac

: "${IMAGE:?}" "${AGENT_IMAGE:?}" "${TASK_ID:?}" "${JUDGE_TOKEN:?}" "${AGENTS:?}" "${FLOW:?}" "${DURATION_S:?}" "${BUDGET:?}"
if [[ "$backend" == docker || "$backend" == dedicated ]]; then
  : "${GPU:?}"
fi
[[ -d "$TASK_DIR" && -f "$TASK_DIR/task.toml" ]] || { echo "cellctl: TASK_DIR missing task.toml: $TASK_DIR" >&2; exit 1; }
cells_root="${CELLS_ROOT:?}"
# agent_volumes runs in a process substitution, where a failure would go unnoticed: check first.
if [[ -n "${SKILLS:-}" ]]; then "$PY" -m kda.skills volumes --root "$cells_root/.skills" "$SKILLS" > /dev/null || exit 1; fi
judge="${JUDGE_DIR:?}"
# docker names take [a-zA-Z0-9_.-] only; a token of several roles' agents holds a "+".
name="kda-agent-${JUDGE_TOKEN//[^a-zA-Z0-9_.-]/-}"

alive() { local f="$1"; [[ -f "$f" ]] && kill -0 "$(cat "$f")" 2>/dev/null; }

# The agent must never have the judge state under its workspace mount.
refuse_judge_in_cell() {
  if [[ -e "$cell/.judge" ]]; then
    echo "cellctl: $cell/.judge is inside the agent's mount; stop the cell, then move it out:" >&2
    echo "  mkdir -p \"$(dirname "$judge")\" && mv \"$cell/.judge\" \"$judge\"" >&2
    exit 1
  fi
}

# The credentials of the accounts this cell's agents name, and no others: AGENTS spells each role
# ROLE=CLI[@NAME]/MODEL:EFFORT. Read-write, so a refreshed token persists.
#   claude@NAME, codex@NAME  this checkout's .humanize/providers/<cli>/NAME (tools/claude-accounts:
#                            a subscription login or an API gateway's URL and key)
#   claude                   the host's ~/.claude/.credentials.json alone (Claude Code rewrites it
#                            in place when the rename onto a bind-mounted file fails)
#   codex                    the host's ~/.codex/auth.json alone
#   agy                      the host's ~/.gemini/antigravity-cli/antigravity-oauth-token alone (agy
#                            rewrites it in place when it refreshes the token)
# The mount points are made here, as this user, so the daemon creates nothing in the cell.
account_mounts() {
  local spec cli acct store
  for spec in $(grep -oE '=[a-z]+(@[A-Za-z0-9._-]+)?/' <<<"$AGENTS" | sort -u); do
    spec="${spec#=}"; spec="${spec%/}"; cli="${spec%%@*}"; acct=""
    [[ "$spec" == *@* ]] && acct="${spec#*@}"
    if [[ -n "$acct" ]]; then
      store="$ROOT/.humanize/providers/$cli/$acct"
      if [[ ! -d "$store" ]]; then
        echo "cellctl: no $cli account '$acct' in $ROOT/.humanize/providers/$cli (tools/claude-accounts login $acct)" >&2
        return 1
      fi
      # Humanize stores providers under the cell's data directory.
      install -d -m 700 "$cell/.local" "$cell/.local/share" "$cell/.local/share/hmz" \
        "$cell/.local/share/hmz/providers" "$cell/.local/share/hmz/providers/$cli" \
        "$cell/.local/share/hmz/providers/$cli/$acct"
      printf '%s\n' -v "$store:/workspace/.local/share/hmz/providers/$cli/$acct"
    elif [[ "$cli" == claude && -f "$HOME/.claude/.credentials.json" ]]; then
      mkdir -p "$cell/.claude"
      [[ -e "$cell/.claude/.credentials.json" ]] || install -m 600 /dev/null "$cell/.claude/.credentials.json"
      printf '%s\n' -v "$HOME/.claude/.credentials.json:/workspace/.claude/.credentials.json"
    elif [[ "$cli" == codex && -f "$HOME/.codex/auth.json" ]]; then
      install -d -m 700 "$cell/.codex"
      [[ -e "$cell/.codex/auth.json" ]] || install -m 600 /dev/null "$cell/.codex/auth.json"
      printf '%s\n' -v "$HOME/.codex/auth.json:/workspace/.codex/auth.json"
    elif [[ "$cli" == agy && -f "$HOME/.gemini/antigravity-cli/antigravity-oauth-token" ]]; then
      install -d -m 700 "$cell/.gemini" "$cell/.gemini/antigravity-cli"
      [[ -e "$cell/.gemini/antigravity-cli/antigravity-oauth-token" ]] \
        || install -m 600 /dev/null "$cell/.gemini/antigravity-cli/antigravity-oauth-token"
      printf '%s\n' -v "$HOME/.gemini/antigravity-cli/antigravity-oauth-token:/workspace/.gemini/antigravity-cli/antigravity-oauth-token"
    fi
  done
}

# What the agent container runs, copied into the cell's .boot (see the layout above): no mount
# source of the agent container names this checkout, and the run's settings reach it through no
# environment variable. The hook is run as the agent, which reads it, so it goes in as code alone.
boot() {
  local b="$cell/.boot" flow="$FLOW"
  rm -rf "$b"
  mkdir -p "$b/hooks"
  cp "$_here/agent-entry.sh" "$_here/launch.py" "$_here/humanize.rev" "$ROOT/src/kda/resources/gpu-run" "$b/"
  [[ "$cmd" != smoke ]] || cp "$_here/smoke/gpu-run" "$b/gpu-run"
  sed '/^#!/!{/^[[:space:]]*#/d}' "$_here/hooks/skill-listing.sh" > "$b/hooks/skill-listing.sh"
  chmod +x "$b/hooks/skill-listing.sh" "$b/gpu-run"
  if [[ "$FLOW" == /opt/kda-flows/* ]]; then
    flow="${FLOW#/opt/kda-flows/}"
    mkdir -p "$b/flows"
    cp -r "$ROOT/workflows/$flow" "$b/flows/$flow"
    rm -rf "$b/flows/$flow/__pycache__"
    flow="/workspace/.boot/flows/$flow"
  fi
  printf 'FLOW=%q\nAGENTS=%q\nBUDGET=%q\nFLOW_PARAMS=%q\n' \
    "$flow" "$AGENTS" "$BUDGET" "${FLOW_PARAMS:-}" > "$b/run.env"
}

agent_volumes() {
  local sub="$judge/transport/submissions/$JUDGE_TOKEN"
  local res="$judge/transport/results/$JUDGE_TOKEN"
  mkdir -p "$sub" "$res" "$cell/.runs" "$cell/repo/.runs/judge/submissions" "$cell/repo/.runs/judge/results"
  # one token per line: mapfile turns these into separate argv entries
  printf '%s\n' -v "$cell:/workspace"
  printf '%s\n' -v "$sub:/workspace/repo/.runs/judge/submissions"
  # Read-only: the judge on the host writes there, and must never write through an agent's link.
  printf '%s\n' -v "$res:/workspace/repo/.runs/judge/results:ro"
  # /workspace/.claude is the cell's own .claude: its sessions and memory (projects/), no skills of
  # the host's (skills/), and the settings below.
  mkdir -p "$cell/.claude/projects" "$cell/.claude/skills"
  # Claude Code lists skills once per session; the hook lists them again after each compaction.
  cat > "$cell/.claude/settings.json" <<'JSON'
{
  "syncClaudeAiSkills": false,
  "autoMemoryEnabled": false,
  "hooks": {
    "SessionStart": [
      {
        "matcher": "compact",
        "hooks": [{"type": "command", "command": "/opt/hooks/skill-listing.sh"}]
      }
    ]
  }
}
JSON
  printf '%s\n' -v "$cell/.claude/settings.json:/workspace/.claude/settings.json:ro"
  # Codex reads a project's .codex/config.toml only for a trusted project, so its bundled system
  # skills (imagegen, openai-docs, skill-creator, ...) are turned off in the cell's own config.
  install -d -m 700 "$cell/.codex"
  printf '[skills.bundled]\nenabled = false\n' > "$cell/.codex/config.toml"
  printf '%s\n' -v "$cell/.boot/hooks:/opt/hooks:ro"
  if [[ "$backend" != dedicated ]]; then
    printf '%s\n' -v "$cell/.boot/gpu-run:/usr/local/bin/gpu-run:ro"
  fi
  if [[ -n "${SKILLS:-}" ]]; then
    "$PY" -m kda.skills volumes --root "$cells_root/.skills" --repo /workspace/repo "$SKILLS"
  fi
  "$PY" -m kda.harness volumes --repo "$cell/repo" --target /workspace/repo
  account_mounts
}

dedicated_args() {
    [[ "$GPU" =~ ^[0-9]+$ ]] || { echo "cellctl: dedicated mode requires one GPU index" >&2; return 1; }
    "$PY" - "$TASK_DIR" "$GPU" "$cells_root/.judge/ledger.csv" <<'PY'
import csv
import sys
from pathlib import Path
from kda.judge.gpu_lease import exclusive_gpus
from kda.judge.ledger import LEDGER_COLUMNS, _ledger_lock
from kda.tasks import load_task_toml
if load_task_toml(Path(sys.argv[1])).gpu_count != 1:
    raise SystemExit("dedicated mode only supports single-GPU tasks")
# Preflight only; the container itself holds this lock for its entire lifetime.
with exclusive_gpus(gpu_indices=(int(sys.argv[2]),)):
    pass
ledger = Path(sys.argv[3])
with _ledger_lock(ledger):
    if not ledger.exists() or not ledger.stat().st_size:
        with ledger.open("w", newline="") as output:
            csv.writer(output).writerow(LEDGER_COLUMNS)
PY
    gpu_uuid="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
    [[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *$'\n'* ]] || { echo "cellctl: cannot resolve GPU $GPU" >&2; return 1; }
    mkdir -p "$judge/work" "$cells_root/.judge/per_workload" "$cells_root/.judge/accuracy"
    # The judge shares this container with the agent it judges. launch.py keeps every agent turn out
    # of /opt/kda-source (the judge and the task, with its holdouts) and /judge (all it keeps), and
    # of nothing else mounted here: whatever is the judge's goes under one of those two.
    runtime_args=(
      -e "CUDA_VISIBLE_DEVICES=$gpu_uuid" -e "NVIDIA_VISIBLE_DEVICES=$gpu_uuid"
      -e PYTHONDONTWRITEBYTECODE=1
      -v "/tmp/kda-gpu-locks/gpu-$GPU.lock:/run/kda-gpu.lock"
      -v "$ROOT/src:/opt/kda-source/src:ro"
      -v "$TASK_DIR:/opt/kda-source/task/$TASK_ID:ro"
      -v "$_here/dedicated.py:/opt/kda-source/launcher/dedicated.py:ro"
      -v "$judge:/judge/cell"
      -v "$cells_root/.judge/ledger.csv:/judge/ledger.csv"
      -v "$cells_root/.judge/ledger.csv.lock:/judge/ledger.csv.lock"
      -v "$cells_root/.judge/per_workload:/judge/per_workload"
      -v "$cells_root/.judge/accuracy:/judge/accuracy"
    )
    if [[ "$as_user" == 0:0 ]]; then
      runtimes="$(docker info --format '{{json .Runtimes}}')" \
        || { echo "cellctl: cannot read the Docker daemon's runtimes" >&2; return 1; }
      if [[ "$runtimes" == *'"nvidia":'* ]]; then
        runtime_args+=(--runtime nvidia)
      else
        # No nvidia runtime: the card goes in through CDI, by UUID when the daemon lists that
        # name, else by index, which a default nvidia-ctk spec has (an older daemon lists none).
        cdi_dirs="$(docker info --format '{{json .CDISpecDirs}}' 2>/dev/null)" || true
        [[ "$cdi_dirs" == *'"'* ]] || {
          echo "cellctl: the rootless Docker daemon has neither the nvidia runtime nor CDI" >&2
          return 1
        }
        devices="$(docker info --format '{{json .DiscoveredDevices}}' 2>/dev/null)" || true
        if [[ "$devices" == *"\"nvidia.com/gpu=$gpu_uuid\""* ]]; then
          runtime_args+=(--device "nvidia.com/gpu=$gpu_uuid")
        else
          runtime_args+=(--device "nvidia.com/gpu=$GPU")
        fi
      fi
    else
      runtime_args+=(--gpus "device=$gpu_uuid")
    fi
    if [[ -d "$ROOT/datasets" ]]; then
      runtime_args+=(-v "$ROOT/datasets:/opt/kda-source/datasets:ro")
      # Workspace staging resolves this symlink before recording the dataset path.
      datasets_real="$(realpath "$ROOT/datasets")"
      runtime_args+=(-v "$datasets_real:$datasets_real:ro")
    fi
    entry=(/opt/kda/.venv/bin/python /opt/kda-source/launcher/dedicated.py
      --gpu "$gpu_uuid" --task "$TASK_ID" --task-dir "/opt/kda-source/task/$TASK_ID"
      --ledger /judge/ledger.csv --per-workload-dir /judge/per_workload
      -- bash /workspace/.boot/agent-entry.sh)
    if [[ "$as_user" != 0:0 ]]; then
      # Keep only the profiling capability after dropping to the workspace owner.
      # This permits NCU without changing the host driver's profiling policy.
      runtime_args+=(--user 0:0 --cap-add PERFMON)
      entry=(setpriv --reuid "${as_user%:*}" --regid "${as_user#*:}" --clear-groups
        --inh-caps +perfmon --ambient-caps +perfmon --bounding-set=-all,+perfmon
        "${entry[@]}")
    fi
}

start_services() {
    refuse_judge_in_cell
    mkdir -p "$cell/.runs" "$judge/work" "$cells_root/.judge/per_workload"
    local backend_flags=(
      --backend "$backend"
      --task-dir "$TASK_DIR"
    )
    if [[ "$backend" == docker ]]; then
      [[ -z "${GPU:-}" ]] || backend_flags+=(--gpu-indices "$GPU")
      [[ -z "${IMAGE:-}" ]] || backend_flags+=(--image "$IMAGE")
    fi
    [[ -z "${KCORAL_URL:-}" ]] || backend_flags+=(--kcoral-url "$KCORAL_URL")
    [[ -z "${SLURM_CONFIG:-}" ]] || backend_flags+=(--slurm-config "$SLURM_CONFIG")
    [[ -z "${REMOTE_DATASETS_DIR:-}" ]] || backend_flags+=(--remote-datasets-dir "$REMOTE_DATASETS_DIR")

    # 1) broker
    if alive "$cell/.runs/broker.pid"; then echo "broker already running"; else
      rm -f "$cell/.runs/gpu.sock"
      setsid nohup "$PY" "$_here/broker.py" --cell "$cell" "${backend_flags[@]}" \
        ${SKILLS:+--skills "$SKILLS" --skills-root "$cells_root/.skills"} >> "$cell/.runs/broker.log" 2>&1 < /dev/null &
      echo $! > "$cell/.runs/broker.pid"
      for _ in $(seq 1 30); do [[ -S "$cell/.runs/gpu.sock" ]] && break; sleep 1; done
      [[ -S "$cell/.runs/gpu.sock" ]] || { echo "cellctl: broker socket did not appear; see .runs/broker.log" >&2; exit 1; }
      echo "broker started (pid $(cat "$cell/.runs/broker.pid"), backend $backend)"
    fi
    # 2) judge
    if alive "$judge/judge.pid"; then echo "judge already running"; else
      setsid nohup "$PY" -u -m kda.judge \
        --submissions-dir "$judge/transport/submissions" \
        --results-dir "$judge/transport/results" \
        --work-root "$judge/work" \
        --ledger "$cells_root/.judge/ledger.csv" \
        --per-workload-dir "$cells_root/.judge/per_workload" \
        "${backend_flags[@]}" \
        >> "$judge/judge.log" 2>&1 < /dev/null &
      echo $! > "$judge/judge.pid"
      sleep 2; alive "$judge/judge.pid" || { echo "cellctl: judge exited; see $judge/judge.log" >&2; exit 1; }
      echo "judge started (pid $(cat "$judge/judge.pid"), backend $backend)"
    fi
}

case "$cmd" in
  services)   # broker + judge only (pre-launch checks with `exec`)
    if [[ "$backend" == dedicated ]]; then
      echo "cellctl: dedicated mode starts its native judge with the agent container; use start" >&2
      exit 1
    fi
    start_services
    ;;
  start|smoke)
    if [[ -n "$(docker ps -q --filter "name=^${name}$")" ]]; then
      echo "cellctl: agent container $name already running" >&2; exit 1
    fi
    refuse_judge_in_cell
    # Resolve the shared runtime before launching a broker, judge or allocation.
    boot
    # Check the exact image before starting services or leasing a card. No accounts mounted.
    docker run --rm --runtime runc --network none --user "$as_user" \
      -v "$cell/.boot:/workspace/.boot:ro" --entrypoint /bin/bash "$AGENT_IMAGE" \
      /workspace/.boot/agent-entry.sh --check-runtime
    # The agent container has no GPU (its jobs go through gpu-run): the plain runc runtime adds no card, even
    # where the daemon's default runtime is nvidia and the image says NVIDIA_VISIBLE_DEVICES=all. Dedicated mode
    # replaces this with its one card.
    runtime_args=(--runtime runc)
    entry=(bash /workspace/.boot/agent-entry.sh)
    if [[ "$backend" == dedicated ]]; then
      [[ "$cmd" == start ]] || { echo "cellctl: smoke runs broker-mode cells only" >&2; exit 1; }
      dedicated_args
      rm -f "$cell/.runs/dedicated-status"
    elif [[ "$cmd" == smoke ]]; then
      # No broker; the stand-in judge answers through the same transport and evaluates nothing.
      mkdir -p "$cell/.runs" "$judge/transport/submissions/$JUDGE_TOKEN" "$judge/transport/results/$JUDGE_TOKEN"
      if ! alive "$judge/judge.pid"; then
        setsid nohup "$PY" -u "$_here/smoke/judge.py" \
          --submissions "$judge/transport/submissions/$JUDGE_TOKEN" \
          --results "$judge/transport/results/$JUDGE_TOKEN" >> "$judge/judge.log" 2>&1 < /dev/null &
        echo $! > "$judge/judge.pid"
        echo "smoke judge started (pid $(cat "$judge/judge.pid"))"
      fi
    else
      start_services
    fi
    # A loop that ended itself leaves its exited container behind under the same name.
    docker rm "$name" >/dev/null 2>&1 || true
    # 3) The agent container runs the flow with the image's Humanize build.
    #    Logs under .runs include hmz-versions.txt, hmz.stderr and hmz.jsonl.
    account_mounts > /dev/null || exit 1  # agent_volumes' process substitution would hide it
    mapfile -t vols < <(agent_volumes)
    docker run -d --name "$name" --user "$as_user" "${fence_caps[@]}" ${NETWORK:+--network "$NETWORK"} \
      -e HOME=/workspace -e USER=agent -e "JUDGE_TOKEN=$JUDGE_TOKEN" -e TERM=xterm \
      "${vols[@]}" "${runtime_args[@]}" -w /workspace/repo "$AGENT_IMAGE" "${entry[@]}" > "$cell/.runs/agent.cid"
    if [[ "$backend" == dedicated ]]; then
      # The controller acknowledges ownership before its slower toolchain checks.
      ready=false
      for _ in $(seq 1 30); do
        [[ "$(docker inspect --format '{{.State.Running}}' "$name")" == true ]] || break
        if grep -qE '^(initializing judge|agent running|judging)' "$cell/.runs/dedicated-status" 2>/dev/null; then
          ready=true; break
        fi
        sleep 1
      done
      if [[ "$ready" != true ]]; then
        docker logs "$name" >&2
        docker stop -t 10 "$name" >/dev/null
        echo "cellctl: dedicated GPU startup failed" >&2
        exit 1
      fi
    fi
    [[ -f "$cell/.runs/started_at_utc" ]] || date -u +%Y-%m-%dT%H:%M:%SZ > "$cell/.runs/started_at_utc"
    date -u +%Y-%m-%dT%H:%M:%SZ >> "$cell/.runs/agent_starts_utc"
    echo "agent container $name started ($(cut -c1-12 "$cell/.runs/agent.cid"))"
    # 4) stopper
    if alive "$cell/.runs/stopper.pid"; then echo "stopper already running"; else
      # The pid file goes before `stop` runs: stop kills a live stopper's process group,
      # which would otherwise be the group running stop itself.
      setsid nohup bash -c "sleep $DURATION_S; rm -f '$cell/.runs/stopper.pid'; bash '$_here/cellctl.sh' stop '$cell' >> '$cell/.runs/stopper.log' 2>&1" \
        > /dev/null 2>&1 < /dev/null &
      echo $! > "$cell/.runs/stopper.pid"
      date -u -d "+${DURATION_S} seconds" +%Y-%m-%dT%H:%M:%SZ > "$cell/.runs/stop_at_utc"
      echo "stop scheduled at $(cat "$cell/.runs/stop_at_utc") UTC"
    fi
    ;;
  stop)
    echo "cellctl stop: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if alive "$cell/.runs/stopper.pid"; then kill -TERM -- "-$(cat "$cell/.runs/stopper.pid")" 2>/dev/null || kill -TERM "$(cat "$cell/.runs/stopper.pid")" 2>/dev/null || true; fi
    rm -f "$cell/.runs/stopper.pid"
    if [[ -n "$(docker ps -aq --filter "name=^${name}$")" ]]; then
      docker stop -t 120 "$name" >/dev/null 2>&1 || true
      docker rm -f "$name" >/dev/null 2>&1 || true
      echo "agent container $name stopped"
    fi
    for pf in "$judge/judge.pid" "$cell/.runs/broker.pid"; do
      if alive "$pf"; then
        pid="$(cat "$pf")"; kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
        kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
        echo "$(basename "$pf" .pid) stopped (pid $pid)"
      fi
      rm -f "$pf"
    done
    rm -f "$cell/.runs/gpu.sock"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$cell/.runs/stopped_at_utc"
    ;;
  status)
    echo "cell: $cell (backend $backend, GPUs ${GPU:-none}, image $IMAGE, task $TASK_ID)"
    echo "agent container: $(docker ps -a --filter "name=^${name}$" --format '{{.Status}}' 2>/dev/null || echo none)"
    if [[ "$backend" == dedicated && -f "$cell/.runs/dedicated-status" ]]; then
      echo "runtime: $(cat "$cell/.runs/dedicated-status")"
    fi
    services=("$cell/.runs/stopper.pid")
    if [[ "$backend" != dedicated ]]; then
      services=("$cell/.runs/broker.pid" "$judge/judge.pid" "${services[@]}")
    fi
    for pf in "${services[@]}"; do
      printf '%-8s %s\n' "$(basename "$pf" .pid):" "$(alive "$pf" && echo "running (pid $(cat "$pf"))" || echo "not running")"
    done
    # Informational lines only: a cell with no judged row yet, or no flow output yet, is still
    # a status that was read (set -e must not turn either into exit 1).
    if [[ -f "$cell/.runs/stop_at_utc" ]]; then echo "stop at: $(cat "$cell/.runs/stop_at_utc") UTC"; fi
    if [[ -f "$cells_root/.judge/ledger.csv" ]]; then
      echo "ledger:"; { grep -F ",$JUDGE_TOKEN," "$cells_root/.judge/ledger.csv" || true; } | tail -n 3 | cut -d, -f1-8
    fi
    if [[ -f "$cell/.runs/hmz.stderr" ]]; then echo "flow:"; tail -n 3 "$cell/.runs/hmz.stderr"; fi
    ;;
  exec)
    shift 2
    if [[ "$backend" == dedicated ]]; then
      if [[ "$as_user" == 0:0 ]]; then
        exec docker exec -w /workspace/repo "$name" "$@"
      fi
      exec docker exec --user 0:0 -w /workspace/repo "$name" setpriv \
        --reuid "${as_user%:*}" --regid "${as_user#*:}" --clear-groups \
        --inh-caps +perfmon --ambient-caps +perfmon --bounding-set=-all,+perfmon "$@"
    fi
    refuse_judge_in_cell
    account_mounts > /dev/null || exit 1  # agent_volumes' process substitution would hide it
    boot
    mapfile -t vols < <(agent_volumes)
    docker run --rm --runtime runc --user "$as_user" "${fence_caps[@]}" ${NETWORK:+--network "$NETWORK"} \
      -e HOME=/workspace -e USER=agent -e "JUDGE_TOKEN=$JUDGE_TOKEN" \
      "${vols[@]}" -w /workspace/repo "$AGENT_IMAGE" "$@"
    ;;
  *) usage ;;
esac
