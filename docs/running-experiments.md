# Running experiments

Use the [launcher](../launcher/README.md) to compare agents on the same
task. Keep the task, GPU and time budget fixed when you change the
[workflow](../workflows/README.md).

## Compare two workflows

This example uses the [external Top-K task](creating-tasks.md#run-an-external-task).
The Ralph Loop starts a fresh session each round. Continue keeps the same
session across rounds. Both runs use the same experiment directory and
skill snapshots.

```sh
run=experiments/compare
for flow in ralph_loop_offline continue_loop_offline; do
  uv run python launcher/stage_cells.py "$run" s1 \
    ../my-tasks/score_topk_selector --gpu b300 --gpus 0 \
    --flow "$flow" --hours 1
done

for cell in "$run"/score_topk_selector/*/*/s1; do
  bash launcher/cellctl.sh start "$cell"
done
```

The two agents share GPU 0 through the broker. Compare accepted submissions
in `$run/.judge/ledger.csv` using the `score` column. Repeat with another
seed to measure variation across runs. Use a new experiment directory to
pick up changes to [skills](../skills/README.md).

## Docker networking

Use the [same Docker daemon](getting-started.md#2-set-up-docker) for
building and launching. If the daemon disables networking by default,
pass `--network=host` to `docker build` and `--network bridge` to
`stage_cells.py`. The agent needs access to its model API. Docker GPU
jobs and judge evaluations run offline.

## Host checks for Nsight Compute

Check the profiler and its Python report API in the selected image.

```sh
docker run --rm --runtime runc --network none kda ncu --version
docker run --rm --runtime runc --network none kda python -c 'import ncu_report'
```

Rootless Docker needs GPU performance counters available to regular
users (`RmProfilingAdminOnly=0`). Ask your administrator to check the
driver setting. Rootful `gpu-run` jobs use `SYS_ADMIN` for profiling.
Use trusted images and agents with that daemon.

## Run a flow by hand

Use a fresh cell staged for the desired workflow and accounts. For
Docker, KCoral and Slurm, `services` starts the broker and judge.
`exec` uses the cell's image, credentials and skill mounts.

```sh
bash launcher/cellctl.sh services "$cell"
bash launcher/cellctl.sh exec "$cell" gpu-run -- nvidia-smi
bash launcher/cellctl.sh exec "$cell" bash /workspace/.boot/agent-entry.sh
bash launcher/cellctl.sh stop "$cell"
```

The third command runs the staged agent in the foreground. Follow
`$cell/.runs/hmz.jsonl` from a second shell. To check the workflow
without starting an agent, run [`hmz flow check` in Docker](../workflows/README.md#testing).

## Stage a workspace from Python

Use the task API to inspect the files an agent receives. `Task.load`
accepts a task path or a name with `tasks_dirs=[...]`.

```sh
uv run python - <<'PY'
from pathlib import Path
from kda.skills import default_skills, stage_skills
from kda.tasks import Task

task = Task.load("../my-tasks/score_topk_selector", language="triton")
cell = Path("experiments/inspect").resolve()
names = default_skills("b300")
task.setup(cell, names)
stage_skills(cell / "repo", [Path("skills") / name for name in names])
print(task.runtime_image, cell / "TASK.md")
PY
```

## Accuracy records

The judge writes one line per workload to
`.judge/accuracy/<submission_id>.jsonl`. Each line identifies the submitted
code and benchmark snapshot. Inspect `checks` for the original inputs
(`eager`), sampled calls (`timed_sample`) and input changes (`rebind`).
A skipped workload has status `not_run`. A check without a measurement
provides no evidence of zero error.

Built-in checks report their own errors and limits. Custom verifiers
report task-specific measurements with `ctx.record_metric("worst_tile", error, limit=bound)` and
`ctx.record_metric("reference_variant", name)` before returning its verdict.
The judge saves the reported metrics without recomputing errors.
Private measurements stay out of agent feedback.

## W&B progress logging

Set `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` in
`.envs/.wandb_env`. Run one sync process per experiment.

```sh
bash launcher/syncctl.sh start experiments/compare
bash launcher/syncctl.sh status experiments/compare
bash launcher/syncctl.sh stop experiments/compare
```

`stop` sends a final update. W&B tracks the verified speedup against
wall time, GPU hours, output tokens and API cost. Set `--once` on
[`kda.judge.wandb_sync`](../src/kda/judge/wandb_sync.py) to replay a finished run.
