# Getting started with KDA

Use Git and [uv](https://docs.astral.sh/uv/) to stage the built-in
[Gated Delta Net prefill task](../tasks/mlsys26/gdn_prefill/) on a CPU.
To run the agent, you also need Docker, a Blackwell GPU and a model account.

## 1. Stage the workspace

Run these commands from the repository root in one shell. On the host,
`uv sync --locked` installs the PyPI release of `hmz` for
[engine workflows](../engine/workflows/README.md#setup) in the project's
Python 3.13 environment. Set `--gpu`
to the [worker model](../skills/README.md) and `--gpus` to the available
device IDs. This example uses GPU 0 on a B300 host for one hour.

The default agent uses your host's Claude Code login. To use a
[named account](claude-accounts.md) or another model, set
[`--agents`](../launcher/README.md#stage_cellspy-flags-and-defaults)
in the staging command. If Docker disables networking by default,
add [`--network bridge`](running-experiments.md#docker-networking).

```sh
uv sync --locked
mkdir -p experiments
run=$(mktemp -d "$PWD/experiments/gdn.XXXXXX")
uv run python launcher/stage_cells.py "$run" s1 gdn_prefill \
  --language triton --gpu b300 --gpus 0 --hours 1
cell=$(realpath "$run"/*/*/*/s1)
head -n 10 "$cell/TASK.md"
ls "$run/.skills"
```

Check the Triton task description and the two skills, `sm100-hardware`
and `kernel-profiling`. The agent will work in `$cell/repo`.

## 2. Set up Docker

### Choose the Docker daemon and GPU target

Use the same daemon for the build and the run. Keep `DOCKER_HOST` if it
already points to your daemon. Otherwise choose the socket for your setup.

```sh
export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"  # rootless
# export DOCKER_HOST=unix:///var/run/docker.sock           # system Docker
docker info
```

### Build the standard image

Run each command from the repository root. Use `-f` to select the
[Dockerfile](../runtimes/) and keep `.` as the build context.

The [`kda` image](../runtimes/Dockerfile) includes CUDA C++, CuTe DSL, Triton
and the agent CLIs. Docker installs the same [pinned Humanize version](../launcher/humanize.rev)
as the host from `uv.lock`. The default FlashKDA target
is B300 or GB300. For B200 or GB200, use
`docker build -f runtimes/Dockerfile --build-arg FLASH_KDA_CUDA_ARCHS=100a -t kda .` instead.

```sh
docker build -f runtimes/Dockerfile -t kda .
docker run --rm --network none --runtime runc kda hmz --version
```

Check [Nsight Compute permissions](running-experiments.md#host-checks-for-nsight-compute)
before profiling. If your daemon disables build networking, see
[network setup](running-experiments.md#docker-networking).

## 3. Start and monitor the agent

Start the [Ralph Loop](../workflows/README.md) from the host.
Each round starts a fresh agent session in the same Git repository,
so the next session can build on previous code and measurements.

```sh
bash launcher/cellctl.sh start "$cell"
bash launcher/cellctl.sh status "$cell"
```

The launcher starts a broker, a judge and a CPU-only agent container.
The agent uses `gpu-run` to benchmark changes, then submits promising
versions for [independent evaluation](README.md#agent-containers-and-gpu-jobs).

<p align="center">
  <img src="figures/execution-infrastructure.svg" width="620" alt="The agent sends benchmark commands to the GPU scheduler and kernel submissions to the judge. Each uses a GPU for its own job.">
</p>

| To inspect | Look in |
| --- | --- |
| Workflow events and progress | `$cell/.runs/hmz.jsonl` |
| Agent startup errors | `$cell/.runs/hmz.stderr` |
| GPU job logs and artifacts | `output.log` and `out/` under `$cell/repo/.runs/jobs/<job_id>/` |
| Development measurements | `$cell/repo/benchmark.csv` |
| Current kernel source | `$cell/repo/solution/` |

## 4. Read the first verdict

After the first evaluation finishes, read the
[judge's feedback](README.md#from-a-submission-to-a-score) on the host.

```sh
cat "$run"/.judge/cells/*/transport/results/*/*/feedback.txt
```

An accepted submission has passed the task's checks. Compare the `score`
in `$run/.judge/ledger.csv` with `1.0`. For this task, `1.2` means a
1.2× geometric mean speedup on the large workloads. The agent can
continue optimizing after acceptance. Use the submission ID to match a
verdict to its ledger row.

To end the experiment early, stop the agent and its services together.
The workspace, commits and results remain on disk.

```sh
bash launcher/cellctl.sh stop "$cell"
```

## Other workloads

We recommend keeping your [task folders outside KDA](creating-tasks.md).
In step 1, replace `gdn_prefill` with a task path such as
`../my-tasks/score_topk_selector`, or select a task by name with
`--tasks-dir ../my-tasks`. Use the new cell path printed by the launcher.

### Optional images

After building `kda`, choose the image for your workload.

| Use case | Image | Build command |
| --- | --- | --- |
| TileLang | [`kda:tilelang`](../runtimes/Dockerfile.tilelang) | `docker build -f runtimes/Dockerfile.tilelang -t kda:tilelang .` |
| [TIRx-lite](blackwell-tirx.md) | [`kda:tirx`](../runtimes/Dockerfile.tirx) | `docker build -f runtimes/Dockerfile.tirx -t kda:tirx .` |
| SGLang kernels | [`kda:sglang`](../runtimes/Dockerfile.sglang) | `docker build -f runtimes/Dockerfile.sglang -t kda:sglang .` |

TileLang and TIRx extend `kda` independently. The [MLA trace tasks](trace-tasks.md)
select `kda:sglang` by default. All four images share the same Humanize build.

### Datasets

Fetch [external datasets](kda-forward-real-workloads.md) once on the GPU host.
Pass the task name or its directory to `--task`.

```sh
uv run python -m kda.datasets fetch --task kda_forward
```
