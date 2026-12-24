# GPU backends

Choose a backend with `launcher/stage_cells.py --backend`. KDA uses the
same backend for development jobs and judge evaluations.

| Backend | Use it when | GPU access |
| --- | --- | --- |
| `docker` | Several agents share local GPUs. | A separate container leases GPUs for each job. |
| `dedicated` | One task has a GPU for the whole run. | The agent and judge take turns on the same device. |
| `kcoral` | A KCoral server manages the GPUs. | The host sends jobs to the server over HTTP. |
| `slurm` | A cluster allocates GPU nodes. | The host submits Pyxis jobs over SSH. |
| [`native`](docker-free.md) | You run directly on a GPU host. | Start the broker and judge with a local Python environment. |

## Local GPUs

### Docker

The default backend lets agents edit their kernels while other jobs use
the GPU. Specify the worker model with `--gpu` and the available device
IDs with `--gpus`. A job requesting multiple GPUs leases them together.

```sh
uv run python launcher/stage_cells.py experiments/local s1 gdn_prefill \
  --gpu b300 --gpus 0,1
```

The broker and judge coordinate GPU access through host locks and NVML.
If another process starts using a leased GPU, Docker retries the job from
its original snapshot. See [Docker setup](getting-started.md#2-set-up-docker)
and [profiling permissions](running-experiments.md#host-checks-for-nsight-compute).

### Dedicated GPU

Use `--backend dedicated` with a single GPU and a task that sets `gpu_count = 1`.

```sh
uv run python launcher/stage_cells.py experiments/dedicated s1 gdn_prefill \
  --backend dedicated --gpu b300 --gpus 0
```

The agent runs benchmarks directly on `cuda:0`. On submission, the
[controller](../launcher/dedicated.py) pauses the agent, waits for the
card to clear and runs the judge. The agent resumes with the verdict.

## Remote GPUs

KCoral and Slurm keep the agent on the local host and run GPU work
remotely. Set `--gpu` to the worker model. The launcher reads the task
from the local checkout or an [external folder](creating-tasks.md).
Place any [datasets](kda-forward-real-workloads.md) on the worker.

### KCoral

Install the client and point the launcher at the server.

```sh
uv sync --extra kcoral
.venv/bin/python launcher/stage_cells.py experiments/remote s1 kda_forward \
  --backend kcoral --gpu b300 --kcoral-url http://127.0.0.1:8080 \
  --remote-datasets-dir /mnt/datasets
```

- Set `--kcoral-runtime` to the server's image tag. The default is `kda`.
  For TileLang use `--language tilelang --kcoral-runtime kda:tilelang`.
- Restrict the unauthenticated service to trusted hosts. Keep the
  bubblewrap sandbox enabled and include the dataset root in
  `--sandbox-readonly-path`. KDA rejects unsandboxed results.
- Set `--max-timeout-seconds` at least 120 seconds above the longest
  request. Cancelling the client leaves a submitted request running until
  it finishes or times out.

The MLSys mixture-of-experts task compiles FlashInfer on the CPU during
prewarm. Set `--workers-per-gpu 2` on the server so another request can
use the GPU while compilation runs.

To opt in, include a judge-only `kcoral_prebuild.py` in the task. When the
server reports a target architecture, KDA passes it as the script's only
argument and hides CUDA devices. The GPU prewarm then uses the same cache
and the remaining time budget. Keep code that requires a live GPU in the
GPU step. Regular evaluations and development commands skip the script.

### Slurm

Build the image for the compute nodes' CPU and GPU architectures.
Export it with Enroot and copy the `.sqsh` file to shared storage.

```sh
enroot import -o kda.sqsh dockerd://kda:latest
```

For a smaller worker image, build the `slurm` target without the agent CLIs.

```sh
docker build -f runtimes/Dockerfile --target slurm -t kda:slurm .
enroot import -o kda-worker.sqsh dockerd://kda:slurm
```

Set `host`, `remote_root` and `image` in `slurm.json`. The login host needs
SSH key access, Slurm commands and `rsync`. Compute nodes need Pyxis and
access to the shared paths. Keep `remote_root` outside the container mounts.

```json
{
  "host": "login.example.invalid",
  "remote_root": "/scratch/example/kda-runs",
  "image": "/scratch/example/images/kda.sqsh",
  "remote_datasets_root": "/scratch/example/datasets",
  "runtime": "kda",
  "pool": {"max_nodes": 4, "time_s": 14400}
}
```

```sh
uv run python launcher/stage_cells.py experiments/cluster s1 kda_forward \
  --backend slurm --gpu gb300 --slurm-config slurm.json
```

[Start the staged cell](../launcher/README.md#managing-a-cell) on the host.
The brokers and judges share allocations when their pool settings match.
Each request runs on one node.

<details>
<summary>Slurm settings and defaults</summary>

| Field | Default | Purpose |
| --- | --- | --- |
| `account`, `partition`, `qos` | Cluster defaults | Select the allocation. |
| `cpus_per_task`, `mem` | `8`, `32G` | Set CPU and memory per step. |
| `min_gpus` | `1` | Request this many GPUs per node. Each job must fit. |
| `runtime` | `kda` | Match the task image, e.g. `kda:tirx`. |
| `python` | `/opt/kda/.venv/bin/python` | Select the worker interpreter. |
| `remote_datasets_root` | Unset | Locate the datasets on shared storage. |
| `ssh_options` | `[]` | Pass extra arguments to SSH and rsync. |
| `squeue_poll_interval_s` | `15` | Set the polling interval in seconds. |
| `pool.min_nodes`, `pool.max_nodes` | `0`, `1` | Keep a minimum number of nodes and cap concurrent allocations. |
| `pool.time_s` | `3600` | Allow the longest job timeout plus 360 seconds and one poll interval. |
| `pool.time_min_s` | Unset | Allow Slurm to offer shorter allocations. |
| `pool.idle_release_s` | `1800` | Release idle nodes above the minimum. |
| `pool.extra_args` | `[]` | Pass extra `salloc` flags. |
| `isolate_network` | `true` | Use separate namespaces. Disabling this gives each request a whole node and host networking. |

The following options default to `false`. For reuse, specify an absolute
image path or a URI pinned by digest.

- `reuse_container` shares a read-only Pyxis filesystem across development
  steps in one allocation. Each step keeps a private home and temporary files.
- `reuse_cuda_cache` seeds the next development job with the previous
  successful job's CUDA driver cache.
- `reuse_submit_check` lets the submission helper reuse a matching fast
  check once. The judge still evaluates every submission.
- `prewarm_on_idle` lets a single-task judge prepare caches on spare capacity.

Jobs in one allocation share a cluster account and PID namespace. Use
separate accounts when the site shares writable paths between containers.
See [SlurmConfig and PoolConfig](../src/kda/backends/slurm.py) for validation
and resource limits.

</details>

## Run GPU jobs

Run these commands in the agent's `repo/` directory. The broker snapshots
the working tree at submission, so later edits apply to the next job.

```sh
gpu-run -- bash scripts/bench_kernel.sh solution/kernel.py --fast
gpu-run -d -- nvidia-smi
gpu-run status
gpu-run wait
```

`gpu-run` streams output and returns the command's exit code. If a job
waits 30 seconds for a GPU, the client returns `75` and the job stays
queued. Use `--wait` to wait through the queue or `-d` to return on submission.

| Command or flag | Action |
| --- | --- |
| `gpu-run ps` | List the workspace's jobs. |
| `gpu-run status [id]` | Show queue position and backend state. |
| `gpu-run logs <id> -f` | Follow a job's output. |
| `gpu-run wait [id]` | Replay output and wait for completion. Defaults to the latest job. |
| `gpu-run cancel <id>` | Request cancellation. |
| `--gpus N` | Request N GPUs for one job. |
| `--timeout SECONDS` | Set the job limit. The default is 900 seconds and the maximum is four hours. |
| `--lock-clock MHZ` | Lock local GPU clocks for a development run. Requires passwordless `sudo nvidia-smi`. |

A timeout returns `124`. The broker uses `125` for backend failures, `2` for
refused requests and `4` for clock lock failures. The judge uses default clocks.

Find logs in `.runs/jobs/<id>/output.log` and artifacts in the adjacent
`out/` directory. The broker appends measurements to `benchmark.csv`
and leaves the working copy intact.

## Submit a kernel

```sh
bash scripts/commit_and_submit.sh solution/kernel.py
python3 scripts/submit_kernel.py list
python3 scripts/submit_kernel.py status
python3 scripts/submit_kernel.py wait
```

The helper runs a fast check, commits changes and queues the contents
of `solution/`. Add `--wait` to block until the verdict. Dedicated cells
always wait. Pass a submission ID to `status` or `wait` to select an older run.

### Submission and result mounts

Each cell has a writable `repo/.runs/judge/submissions/` directory and a
read-only `repo/.runs/judge/results/` directory. Their host paths are under
`<run>/.judge/cells/<token>/transport/`.

| File | Contents |
| --- | --- |
| `_queue.json` | Running and queued submissions |
| `<id>/status.json` | State, queue position and backend progress |
| `<id>/feedback.txt` | Final verdict and diagnostics |
| `<id>/report.json` | Ledger row and timing mode when recorded |

The judge uses a [private task snapshot](creating-tasks.md#public-and-private-files)
and records verified results in `.judge/ledger.csv`. See the
[five evaluation stages](designing-judges.md#1-five-stages-of-evaluation).

## Test the launcher on a CPU

Use `bash launcher/cellctl.sh smoke "$cell"` on a staged Docker cell.
The workflow uses its configured model. The broker and judge simulate
GPU jobs and verdicts, so the reported timings are synthetic.
