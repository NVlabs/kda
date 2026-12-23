# Running without Docker

Use the native backend on a local GPU host. Install KDA with `uv sync`
and prepare a Python environment with the task's CUDA and Python dependencies.
[Fetch its datasets](kda-forward-real-workloads.md) on that host.

Native jobs share the host filesystem and network. Use separate OS accounts
when the agent and judge need independent access controls.

## Start the judge

Set `EXP` to the experiment directory, `ENV` to the directory containing
the GPU environment's `.venv` and `CUDA_HOME` to the CUDA toolkit.
The example serves one [external task](creating-tasks.md).

```sh
uv run python -m kda.judge \
  --backend native --task-dir ../my-tasks/score_topk_selector \
  --submissions-dir "$EXP/.judge/submissions" \
  --results-dir "$EXP/.judge/results" \
  --work-root "$EXP/.judge/work" \
  --ledger "$EXP/.judge/ledger.csv" \
  --per-workload-dir "$EXP/.judge/per_workload" \
  --native-python "$ENV/.venv/bin/python" \
  --native-env "PATH=$ENV/.venv/bin:$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin" \
  --native-env "CUDA_HOME=$CUDA_HOME" \
  --native-env "LD_LIBRARY_PATH=$CUDA_HOME/lib64"
```

Use `--tasks-dir ../my-tasks` to discover a collection or `--gpu-indices 0,1`
to limit the available GPUs. Each judge uses one Python environment.
KDA checks its files before and after each evaluation. Use
`--native-env-root PATH` to include additional libraries in these checks.

## Connect the workspace

In a second shell, use the same `EXP` and point the staged workspace at
its own submission and result directories. Set a fresh token per cell.

```sh
export JUDGE_TOKEN="c$(python3 -c 'import secrets; print(secrets.token_hex(6))')"
export JUDGE_SUBMISSIONS_DIR="$EXP/.judge/submissions/$JUDGE_TOKEN"
export JUDGE_RESULTS_DIR="$EXP/.judge/results/$JUDGE_TOKEN"
```

## Run a GPU job

Put KDA's `.venv/bin` on the agent's `PATH`. In the cell's `repo/`,
`gpu-run` uses the local broker or starts a worker when no broker is running.

```sh
gpu-run -d -- bash scripts/bench_kernel.sh solution/kernel.py --fast
gpu-run status
gpu-run wait
```

Use [`gpu-run`](backends.md#run-gpu-jobs) for development jobs so the worker
and judge coordinate access to the same GPUs. The judge records the
environment digest with a `native:` prefix.
