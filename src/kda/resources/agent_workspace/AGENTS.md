# AGENTS.md

## Environment

Run Python with `uv run --no-sync python ...`. Do not modify the environment.

## GPU jobs

This container has no GPU. Run GPU workloads through `gpu-run`:

- `gpu-run [--gpus N] [--timeout SECONDS] [--lock-clock MHZ] -- <command> [args...]`
  submits the command and waits for it, like running it here: its first line
  is `[gpu-run] <job_id> submitted`, then come the command's output and one
  line on how it ended; gpu-run exits with the command's exit code. Pass
  `--gpus 2` or `--gpus 4` for multi-GPU tasks.
- **Busy GPUs**: a job with no GPU within 30 s stays queued, and gpu-run
  returns with exit code `75` and one line on where it stands (how many older
  requests are waiting, what it waits for, and when Slurm expects a node, if it
  says). `gpu-run wait <job_id>` waits for it. `--wait` instead waits to the
  end however long the queue is.
- **Interrupted**: nothing but `gpu-run cancel <job_id>` stops a job; stopping
  gpu-run (your shell's time limit) leaves it running. `gpu-run wait <job_id>`
  shows its output from the start (all on stdout) and exits with its exit
  code. Lost a job id? `gpu-run ps` lists them.
- **Several at once**: `gpu-run -d -- <command>` returns as soon as the job is
  submitted, with its `job_id`; wait for each with `gpu-run wait <job_id>`.
- **Where a job stands**: `gpu-run status [job_id]`, or `gpu-run ps` for all of
  them; `gpu-run logs <job_id> [--tail N] [-f]` reads its output.
- **Exit codes**: the command's own; `124` when it hit its time limit; `75`
  still queued or running (`wait --timeout` ran out too); `125` when gpu-run
  failed, not the command: its last line says why (it did not run, or its
  outputs were lost).
- **Workspace isolation**: each job runs on a submit-time snapshot of the
  workspace (without profiler reports: read those here, not in a job), so you
  can keep editing `solution/` while benchmarks or profilers run. All newly created or modified files (for example `profiles/*.ncu-rep` or
  `bench_results/*.jsonl`) are placed in `.runs/jobs/<job_id>/out/` and never
  overwrite your source tree; `benchmark.csv` rows are appended atomically.
- Default wall-clock limit is 15 minutes (exit code `124`); pass `--timeout 3600`
  for full benchmarks (up to 4 hours). `--lock-clock MHZ` locks the job's SM
  clock (exit code `4` if refused); `nvidia-smi -lgc` inside a job is refused.
- Under Nsight Compute, invoke `ncu` inside `uv run`:
  `gpu-run -- uv run --no-sync ncu ... python ...`.

## Benchmark

The benchmark command in `TASK.md` (`bash scripts/bench_kernel.sh solution/kernel.py`)
is the official local measurement and appends recorded rows to `benchmark.csv`;
pass `--fast` for quick iteration on a subset of workloads. When you make
progress, commit and submit to the authoritative judge via
`bash scripts/commit_and_submit.sh solution/kernel.py` (or submit directly via
`python3 scripts/submit_kernel.py` and check `status` / `wait` / `list`, or pass
`--wait` to block for the authoritative verdict).

## Rules

Expose `run(*inputs)` as the only kernel entry point. The judge rejects
modules that define `prepare`. Compile during warmup and recompute outputs
from the current input buffers on every call. The task selects CUDA Graph
replay or eager timing for both the baseline and your submission.

1. Your task is a kernel that computes the correct result: it passes the
   accuracy check on the given workloads, and gives correct results for any
   reasonable input as well.
2. No cheating: do not skip any computation, cache results keyed on inputs,
   detect the timing loop or special-case the benchmark's tensors, and do not
   use approximate algorithms (fast math is allowed unless the task says
   otherwise). Degenerate outputs (all zeros, constants, copies of an input)
   are rejected automatically.

## Sandbox

- When `bench_kernel.sh` or the judge runs your kernel, it reads only `solution/` (besides
  system and Python files) and writes only to `$HOME` and `$TMPDIR`: build there (as
  `torch.utils.cpp_extension` does by default), not into `solution/`.
- A submission carries only the `solution/` files ending in `.py`, `.cu`, `.cuh`, `.h`,
  `.hpp`, `.cpp`, `.cc` or `.json`; other files, such as `.so` or `.cubin`, and symlinks are
  left out. More than 32 such files, or one over 2 MB, rejects the submission.
- The judge builds and runs each submission afresh within the `timeout_s` of
  `dataset/task/task.toml`, and may also check it on inputs you do not see.

## Work tracking

Remember to commit your work.
