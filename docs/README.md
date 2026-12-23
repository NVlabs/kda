# How KDA runs a kernel task

**[Get started](getting-started.md)** · [Agent containers](#agent-containers-and-gpu-jobs) · [Five-stage judge](#from-a-submission-to-a-score) · [Guides](#guides)

Each [task](creating-tasks.md) defines an operator, workloads, accuracy
requirements and a baseline. KDA creates a **cell** for each combination
of task, workflow, agent configuration and seed. Cells share GPUs and
keep separate Git histories.

## Agent containers and GPU jobs

<p align="center">
  <img src="figures/execution-infrastructure.svg" width="660" alt="A CPU-only agent sends development commands to the GPU scheduler and kernel files to an independent judge. Both use the configured GPU backend.">
</p>

**In Docker mode, each agent runs in a CPU container and leases GPUs on demand.**
The [launcher](../launcher/README.md) starts the broker and judge on
the host. The agent runs these commands in `/workspace/repo`.

```sh
gpu-run -- bash scripts/bench_kernel.sh solution/kernel.py --fast
bash scripts/commit_and_submit.sh solution/kernel.py
```

**Benchmark.** The broker snapshots the working tree and runs the command
in a separate GPU container. It returns profiles to `.runs/jobs/` and
appends measurements to `benchmark.csv`. Other agents can use the GPU
while this agent studies the results.

**Submit.** The helper checks and commits the solution, then sends only
the files in `solution/` to the judge. The judge evaluates the submission
against a read-only copy of the original task. The agent can keep editing
or run `python3 scripts/submit_kernel.py wait` for the verdict.

See [GPU backends](backends.md) for remote workers and dedicated GPUs,
or [run directly on the host](docker-free.md).

## From a submission to a score

<p align="center">
  <img src="figures/judge-defense.svg" width="660" alt="Stages 0 to 2 report errors, stage 3 reports a private pass or fail, and stage 4 measures the verified kernel.">
</p>

**The judge checks correctness before timing.** Stages 0 through 2
report file errors and public test failures. For example, a Top-K kernel
that processes only complete 32-column tiles can pass a 256-column smoke test
yet miss the last 29 columns of a 317-column input. The agent can
reproduce the failing shape and fix its tail handling.

Stage 3 checks private inputs when the task provides them. The agent
learns only whether the kernel passed. Stage 4 times the candidate and
baseline on the same GPU and checks the output again with new inputs.

An accepted kernel can still be slower than the baseline. Read the verdict
in `feedback.txt` and compare [scores](creating-tasks.md#scoring-modes) in
`.judge/ledger.csv`. A speedup above `1.0×` means the candidate ran faster.

## Guides

| I want to… | Read |
| --- | --- |
| Start from a serving engine | [Engine to kernel](../engine/workflows/engine_to_kernel/README.md) · [Kernel to engine](../engine/workflows/kernel_to_engine/README.md) · [Engine skills](../engine/README.md) |
| Define an operator | [External tasks](creating-tasks.md) · [Use a trace](trace-tasks.md) · [Fetch datasets](kda-forward-real-workloads.md) |
| Configure an agent | [Workflows](../workflows/README.md) · [GPU skills](../skills/README.md) · [Claude accounts](claude-accounts.md) |
| Manage a run | [Launcher](../launcher/README.md) · [Experiments](running-experiments.md) · [GPU backends](backends.md) · [TIRx on Blackwell](blackwell-tirx.md) |
| Design a correctness check | [Top-K demo](../examples/custom_task_example/README.md) · [Judge design](designing-judges.md) · [Error bounds by kernel](kernel-acceptance.md) · [Baseline self-check](creating-tasks.md#check-the-baseline) |
| Share a verified kernel | [Export to Hugging Face](huggingface-export.md) |

Run `uv run pytest` from the repository root for the CPU suite. See
[workflow testing](../workflows/README.md#testing) for checks that use
the Humanize runtime in Docker. The [engine tests](../engine/workflows/README.md#tests)
need Python 3.13 with Humanize.
