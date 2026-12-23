# Using your own tasks

**We recommend keeping custom tasks outside the KDA repository.**
The launcher can read tasks from another checkout or a shared folder
mounted on the host.

## Run an external task

From the KDA root, pass the folder containing `task.toml`. Here we use
the [Top-K example](../examples/custom_task_example/README.md) in a sibling folder.

<details>
<summary>Try this with the bundled example</summary>

```sh
mkdir ../my-tasks
cp -R examples/custom_task_example/score_topk_selector ../my-tasks/
```

</details>

```sh
uv run python launcher/stage_cells.py \
  experiments/topk s1 \
  ../my-tasks/score_topk_selector \
  --gpu b300 --gpus 0
```

To run the same task by name, add its parent directory with `--tasks-dir`.

```sh
uv run python launcher/stage_cells.py \
  experiments/topk s2 \
  score_topk_selector \
  --tasks-dir ../my-tasks \
  --gpu b300 --gpus 0
```

Repeat `--tasks-dir` to search multiple directories. KDA scans each one
recursively and requires unique task names across all directories.
Omitting the task name stages **all discovered tasks**, including the built-ins.

[Start the cell](../launcher/README.md#managing-a-cell) with the path the
launcher prints. Keep the original task available to the judge while
the agent works on its public copy.

<details>
<summary>Task arguments for each tool</summary>

| Tool | Single task | Collection |
| --- | --- | --- |
| Launcher | `--task PATH` or positional path | `NAME --tasks-dir DIR` |
| Datasets and [baseline check](#check-the-baseline) | `--task PATH` | `--task NAME --tasks-dir DIR` |
| Standalone judge | `--task-dir PATH` | `--tasks-dir DIR` |
| Python | `Task.load(path)` | `Task.load(name, tasks_dirs=[folder])` |

</details>

## Define the task

| File | What to put there |
| --- | --- |
| `task.toml` | Task name, languages, evaluation entry point and scoring policy |
| `TASK.md` | Operator, input and output layouts, constraints and benchmark command |
| `baseline.py` | The implementation KDA times against the candidate |
| `eval.py` or `trace.json` | Workloads, correctness reference and checks for each output |
| `holdout.py` | Optional private checks |
| `manifest.json` | Optional list of external data files and their checksums |

### `task.toml` schema reference

Match `name` to the directory name. Start with a lowercase letter or digit
and use only `a-z`, `0-9`, `_` and `-`. The [Top-K evaluator](../examples/custom_task_example/score_topk_selector/eval.py)
classifies inputs with at least 256 rows as large.

```toml
name = "score_topk_selector"
languages = ["cuda", "cute", "triton", "tilelang", "tirx"]

[runtime]
default = "kda"
tilelang = "kda:tilelang"
tirx = "kda:tirx"

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
axis = "num_rows"
large_min = 256
```

KDA uses the image for the selected language or falls back to `default`.
For SGLang kernels, set `default = "kda:sglang"`. See the
[image builds](getting-started.md#optional-images) and the
[task loader](../src/kda/tasks/loader.py) for all options.

<details>
<summary>Optional task settings</summary>

| Option | Default | Use |
| --- | --- | --- |
| `pack`, `definition` | Parent folder, task name | Group tasks and name the operator |
| `gpu_count` | `1` | GPUs per evaluation on one node. Use `gpu-run --gpus N` for a development job. |
| `[runtime].agent_image` | `"self"` | Use the same image as GPU jobs or specify a separate agent image |
| `[eval].timeout_s` | `1800` | Evaluation time limit in seconds |
| `[eval].prewarm` | `false` | Build caches before evaluation. `prewarm_timeout_s` defaults to 1800. |
| `[workspace].baseline` | `"baseline.py"` | Python file or directory containing `kernel.py` and its dependencies |

</details>

### Evaluation

The agent implements `run(*inputs)` in `solution/kernel.py`. For a script task, use
[`run_task`](../src/kda/harness/pipeline.py) to define inputs, a reference,
a timing baseline and [per-output checks](designing-judges.md).
For a [trace task](trace-tasks.md), set `runner = "trace"` and `entry = "trace.json"`.

[Calibrate the error bounds](kernel-acceptance.md) on representative inputs
and record the checks for each output in `TASK.md`.

The evaluator accepts `--candidate` and an optional `--fast` for development.
With prewarming enabled, it also handles `--prewarm` without a candidate.

### Timing mode

The judge measures the baseline and candidate with the same timing mode
on the same GPU.

| Mode | Script | Trace | What CUPTI measures |
| --- | --- | --- | --- |
| CUDA Graph (default) | `timing_mode="cuda_graph"` | `"timing": {"mode": "cuda_graph"}` | Replay of GPU work captured from `run` |
| Eager | `timing_mode="eager"` | `"timing": {"mode": "eager"}` | GPU activity from first to last operation, including dispatch gaps |

Use eager timing with a module baseline when each call makes decisions
based on GPU results. Pass known layout metadata to both implementations
and keep input-dependent work in `run`.

### Scoring modes

By default, `score` is the geometric mean speedup on large workloads.
Choose one rule under `[size_policy]`.

| Rule | Large workloads |
| --- | --- |
| `axis` and `large_min` | The named axis meets or exceeds the threshold. |
| `any = [{axis = "m", large_min = 64}, {axis = "n", large_min = 128}]` | At least one threshold is met. Supply both axes. |
| `all_large = true` | All workloads |
| `mode = "from_row"` | Rows labeled `size_class = "large"` |

For trace tasks, `[scoring] mode = "hidden"` scores only timed private rows.
KDA divides their weighted total baseline time by their weighted total
candidate time. In this mode `[size_policy]` is optional.
See [scoring on hidden shapes](designing-judges.md#5-scoring-on-hidden-shapes).

### Check the baseline

Run the full judge on a GPU after changing the task. Choose a fresh output
directory. Omit `--language` to test all configured languages.

```sh
uv run python tools/judge_matrix.py run --out matrix-topk \
  --task ../my-tasks/score_topk_selector --language cuda
cat matrix-topk/summary.json
```

The baseline should pass. If the task deliberately requires more accuracy,
set `[workspace].correct_reference` to a passing implementation. The judge
still times the original baseline. Hidden scoring also checks
`[scoring].time_budget_s`, which defaults to 600 seconds.

## Public and private files

The launcher copies public task files into `repo/dataset/task/` and the
baseline into `repo/baseline_kernels/`. Put optional reading material in
`reference/`. The agent submits only `solution/`.

The judge keeps `holdout.py`, `*_holdout.py`, `*.hidden.jsonl`, the correct
reference and files matched by `[workspace].judge_only` outside the agent's
workspace. Each evaluation uses a [snapshot](../src/kda/judge/snapshot.py)
of the full task and harness. Its digest is `benchmarks_sha`.

For [external datasets](kda-forward-real-workloads.md), list `datasets`
and include `manifest.json` or `manifests/<name>.json`. Use `judge_datasets`
and a separate manifest for private inputs.

### Single-shape tasks

Keep one workload and describe its exact shape in `TASK.md`. Use
`all_large = true` and vary the input values in `holdout.py`.
For a trace, keep the matching `dev` ID and member. Give a dataset
subset its own name and manifest.
