# KDA launcher

The launcher creates one workspace, or **cell**, per task, workflow, agent
configuration and seed. Run the commands below from the KDA root.

## Stage a cell

Keep [custom tasks](../docs/creating-tasks.md) in a separate directory.
Pass the path to a task, or select it by name from a collection.

```sh
uv run python launcher/stage_cells.py experiments/topk s1 \
  score_topk_selector --tasks-dir ../my-tasks --gpu b300 --gpus 0
```

You can replace `score_topk_selector --tasks-dir ../my-tasks` with
`../my-tasks/score_topk_selector`. To run a built-in task, use its name.
Omitting task names stages all discovered tasks, including the built-ins.

## Managing a cell

Use the path printed by `stage_cells.py`. The example below starts the
agent and checks its progress on the host.

```sh
cell=$(realpath experiments/topk/score_topk_selector/*/*/s1)
bash launcher/cellctl.sh start "$cell"
bash launcher/cellctl.sh status "$cell"
```

| `cellctl.sh` command | Action |
| --- | --- |
| `start` | Start the broker, judge and agent. A stopped cell resumes its saved Humanize run when available. |
| `status` | Show service state, stop time, recent scores and agent logs. |
| `stop` | Stop the cell and keep its Git history, logs and results. |
| `services` | Start the broker and judge for [manual runs](../docs/running-experiments.md#run-a-flow-by-hand). |
| `exec` | Run a command in the cell's environment, for example `bash launcher/cellctl.sh exec "$cell" gpu-run -- nvidia-smi`. |
| `smoke` | Test the workflow with a simulated GPU broker and judge. |

Use a new seed such as `s2` for an independent run. To stop all cells
for one seed, run this command from the host.

```sh
for cell in experiments/topk/*/*/*/s1; do
  bash launcher/cellctl.sh stop "$cell"
done
```

### `stage_cells.py` flags and defaults

| Option | Usage |
| --- | --- |
| `--task`, `--tasks-dir` | Repeat `--task` to select tasks and `--tasks-dir` to add search roots. |
| `--gpu`, `--gpus` | Give the worker GPU model and the local device IDs it may lease. Dedicated mode takes one ID. |
| `--backend` | Choose `docker` (default), `dedicated`, `kcoral` or `slurm`. See [backend setup](../docs/backends.md). |
| `--language` | Defaults to `cuda`. The task selects its [runtime image](../docs/creating-tasks.md#tasktoml-schema-reference). |
| `--flow`, `--flow-params` | Choose a [workflow](../workflows/README.md) and pass `KEY=VALUE` pairs. The default is the Ralph Loop. |
| `--agents` | Bind each role with `-a ROLE=CLI/MODEL:EFFORT`. The default is `-a agent=claude/claude-opus-5-5:max`. |
| `--skills` | Replace the [default skills](../skills/README.md) with a comma-separated list. Use `--skills ''` to disable them. |
| `--hours`, `--tokens`, `--dollars` | Set the duration, output tokens in millions and API cost. |
| `--store` | Set the physical storage directory. The default is `<run>/.store/`. |

Run `uv run python launcher/stage_cells.py --help` for all options.
With `--hours`, the host allows ten extra minutes for shutdown.
Otherwise it stops the cell after 12 hours.

## Humanize

The host and [Docker images](../docs/getting-started.md#2-set-up-docker)
use `hmz run` from the same [pinned PyPI version](humanize.rev).
After an upgrade, run `uv sync --locked` and rebuild the standard image
and any optional images you use. The launcher checks the image version
and [isolation rules](launch.py) before it starts the cell.

The launcher sets `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=0` by default.
Claude Code 2.1.339 or newer can run background commands, and Humanize
waits for their completion and Claude's final reply within the turn budget.
An explicit value on the Claude account takes precedence.

The launcher mounts the credentials for the selected roles. Use
[Claude accounts](../docs/claude-accounts.md) for named subscriptions
and gateways. See [running experiments](../docs/running-experiments.md)
for networking, profiling and W&B.

## Layout

The printed path `<run>/<task>/<flow>/<agents>/<seed>` points to the
cell, mounted at `/workspace` in Docker.

| Path on the host | Contents |
| --- | --- |
| `<cell>/TASK.md` and `<cell>/repo/` | Agent instructions, kernel sources and development measurements |
| `<cell>/cell.env` | Task directory, images, GPUs, workflow and budget |
| `<cell>/.runs/` | Broker logs, GPU jobs and Humanize events |
| `<cell>/.local/share/hmz/` | Resumable sessions and provider mounts |
| `<run>/.skills/` | Read-only skill snapshots shared across seeds |
| `<run>/.judge/cells/<token>/` | [Submission queue and results](../docs/backends.md#submission-and-result-mounts) for one cell |
| `<run>/.judge/` | Shared `ledger.csv`, per-workload results and W&B state |
