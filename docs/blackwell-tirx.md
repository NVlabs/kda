# TIRx on Blackwell

Select `--language tirx` to write kernels in
[TIRx-lite](https://github.com/mlc-ai/TIRx-kernels/blob/v0.1.3/tirx_kernels/tirx_lite/README.md).
We used TIRx for the [Kimi Delta Attention forward pass](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/).

## Build and check the image

[Build `kda` for your GPU](getting-started.md#build-the-standard-image)
first. The [TIRx image](../runtimes/Dockerfile.tirx) adds the compiler,
TIRx-lite and offline simulation tools.

```sh
docker build -f runtimes/Dockerfile.tirx -t kda:tirx .
docker run --rm --network none --runtime runc kda:tirx python /opt/tirx/check.py
```

The [probe](../runtimes/tirx/check.py) compiles for `sm_100a` and `sm_103a`
on the CPU. Add `--gpu` to run the kernel on a Blackwell GPU.

## Run the probe in a cell

This example uses a B300. For [remote execution](backends.md#remote-gpus),
select a worker built from `kda:tirx`.

```sh
uv run python -m kda.datasets fetch --task kda_forward
uv run python launcher/stage_cells.py experiments/tirx s1 kda_forward \
  --language tirx --gpu b300 --gpus 0
cell=$(realpath experiments/tirx/kda_forward/*/*/s1)
bash launcher/cellctl.sh services "$cell"
bash launcher/cellctl.sh exec "$cell" gpu-run -- python /opt/tirx/check.py --gpu
bash launcher/cellctl.sh stop "$cell"
```

The launcher selects `kda:tirx` for the agent, GPU jobs and judge.
Use `--image kda:tirx` for a standalone Docker broker or judge.

## Tools in the image

| Tool | Use |
| --- | --- |
| `/opt/tirx/tirx_kernels/tirx_lite/README.md` | Read the authoring guide. |
| `tirx_harness.numsim` | Simulate a kernel on the CPU. |
| `tirx_harness.numsim.checkers` | Check synchronization and data races. |
| `tirx_harness.dump_kernel` | Inspect compiler output. |

## Rootless Docker

KDA uses the current user's rootless socket by default. For a different
socket, [set `DOCKER_HOST`](getting-started.md#choose-the-docker-daemon-and-gpu-target)
before building or launching. The worker needs the NVIDIA container runtime
or CDI devices. Check [profiling permissions](running-experiments.md#host-checks-for-nsight-compute)
before running Nsight Compute.
