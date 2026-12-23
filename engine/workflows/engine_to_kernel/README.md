# Engine to kernel

Profile a service or a model entry point and package its bottlenecks
as KDA tasks. Each stage starts a fresh engineer session from the
approved files. Repairs stay in that session. A second model reviews
each handoff in a fresh read-only session.

## Run

Start in an empty campaign directory and write `BRIEF.md`. Quote the
human's constraints verbatim.

```text
Deployment: <model, engine revision, image, GPUs, serving flags>
Traffic: <where requests come from and how to replay them>
Question: <the decision these tasks should support>
Resources: <cluster, nodes, hours, storage>
Deliverable: <pilot, scan or batch, and the task format>
Constraints: <the human's words>
Launcher: <service command or direct model invocation>
```

Set `EDA` in the [setup](../README.md#setup). This example runs all three
stages. For a pilot or inventory alone, add `-p through=pilot` or
`-p through=scan` to match the brief.

```sh
hmz exec -f "$EDA/workflows/engine_to_kernel" \
  -a engineer=codex/gpt-6:high -a reviewer=claude/claude-opus-5-5:high \
  -p budget.duration=PT3H --backup none "Execute BRIEF.md"
```

The reviewer must use a different model from the engineer. The engineer
needs a trusted environment that can launch jobs. The reviewer reads
local files only and has no network access. Keep the evidence it needs
in the campaign directory, and keep credentials and sensitive tensors
out.

| Param | Default | Meaning |
| --- | --- | --- |
| `through` | `batch` | Last stage to run: `pilot`, `scan` or `batch` |
| `after_review` | empty | Resume after a passed pilot or scan review |
| `repairs` | `1` | Corrections allowed after each review |

## Pilot

Use the project's launcher. Check imports, script syntax, profiler
access and output paths before loading weights. Run a small sample of
real traffic with dumps off. Trace one short window per deployment.
[SGLang example](../../skills/engine-profiling/tools/capture/examples/sglang/README.md#short-profile)

In `PILOT.md`, link the trace to the real inputs, execution modes and
step shapes. For a diffusion model this can be a denoising step.
For a serving engine include graph padding where used. Note gaps that could change the choice
and how to bound the next run. Leave kernel ranking to Scan.

## Scan

Reuse the trace. For Kineto, run
[`inventory.py`](../../skills/engine-profiling/tools/steady/inventory.py)
once over the available windows. Keep the full inventory, including
unknown symbols. Separate summed kernel time, GPU busy time and wall
time. Investigate sources and overlap where they affect selection.
In `SCAN.md`, explain which interfaces to optimize or fuse and why.
`through=scan` ends here.

For a batch, [capture a small sample](../../skills/engine-profiling/tools/capture/README.md)
at each chosen call site. Check counts, served shapes, changing indices,
aliasing and stock replay. Use [task contract §§2–3](../../skills/kernel-task-contract/SKILL.md)
for shape limits and workload design. Share captures across tasks. Check byte quotas and split by source request
or trajectory. List the variants actually replayed and flag missing paths
for Batch. The splits can cover different shapes.

## Batch

Reuse valid samples and capture only missing cases. Replay each task
outside the engine, including in-place writes. Link workloads to
requests, sources and files. Explain the weights and timing mode.

[Calibrate each output](../../skills/kernel-task-contract/reference/precision-contract.md#calibrating-error-bounds)
on real inputs. Compare stock or a verified substitute and permitted
variants to an independent reference. Explain the gap between measured
errors and each limit. Check discrete decisions, ties and affected
graph paths directly. Keep diagnostic probes untimed.

Run the real judge on the frozen package with a known-correct baseline
over every public and hidden row. For hidden-scored KDA traces, use
[`task_check.py`](../../skills/kernel-task-contract/tools/README.md#task_checkpy)
to check the export and self-run fingerprint. Keep its report outside
the kernel agent's workspace. In `BATCH.md`, resolve deferred paths,
link the tasks and evidence, and report queue and execution times
separately. Note remaining risks.
The flow stops before kernel development.

## Reviews and resume

The reviewer answers `pass`, `fix` or `blocked` and cites a file or a
recomputed number. It looks for shortcuts that would pass, correct
kernels that would fail and judge costs that do not fit the goal. It
asks for a fix only for a real risk and never launches a job. A fix
sends only the current stage back to the engineer. Reviews are saved as
`review/<stage>-<n>.json`.

Check the latest requested review for `pass`. A budget stop can leave
a completed note with a `pending` review, even on exit code zero.
Reserve time for that review. Reuse valid evidence on resume.

To resume in the same directory, pass the latest passed review of a
stage, such as `-p after_review=review/pilot-0.json`. The flow refuses a
review whose note changed afterward or that a newer attempt superseded.
A scan review counts only if it was made for a batch on the latest pilot
review. If the deployment or the question changed, run the affected
stage again.

The engineer records every job it starts and releases them all before
the last handoff. After a failure the flow asks it to clean up and write
`RELEASE.md`. A hard kill or an exhausted budget can skip that turn, so
check for leftover jobs before resuming.

## Run the exported task in KDA

You can [review each task](../task_review/README.md) before launching
kernel agents. Keep the export in the campaign directory. From the KDA
root, pass the directory containing the task's `task.toml`.

```sh
uv run python launcher/stage_cells.py experiments/serving s1 \
  ../campaign/tasks/my_attention --gpu b300 --gpus 0
```

Or replace the path with `my_attention --tasks-dir ../campaign/tasks`.
Omitting the name stages all discovered tasks, including the built-ins.
