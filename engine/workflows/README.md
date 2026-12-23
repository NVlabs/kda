# Engine workflows

Run these [Humanize](https://github.com/humanfia/humanize) workflows on a
host with access to the deployment.

| Flow | Input | Output |
| --- | --- | --- |
| [`engine_to_kernel`](engine_to_kernel/README.md) | Deployment and traffic | Profile, inventory and kernel tasks |
| [`task_review`](task_review/README.md) | Packaged tasks and evidence | Review by task |
| [`kernel_to_engine`](kernel_to_engine/README.md) | Frozen submissions and judge records | Integration verdict and report |
| [`daily_meeting`](daily_meeting/README.md) | Project brief | Reviewed plan and worker assignments |

## Setup

From the KDA repository root, install the pinned Humanize beta
and activate the host environment. Use `hmz run` for shell commands
and `hmz tui` for interactive sessions.

```sh
uv sync --locked
. .venv/bin/activate
export EDA="$PWD/engine"
hmz --version
```

For a standalone EDA checkout, run `uv tool install --python 3.13 'hmz[kimi,tui]==0.5.0b1'`
and set `EDA` to the checkout root.

Sign in to the agent CLIs. Keep the environment active when you change
to a campaign directory. Copy the [skills](../README.md#engine-skills)
you need into the agent's skills directory and name them in the brief.

You can run any flow by path. For the daily meeting in the `hmz` terminal,
register the flow first.

```sh
hmz flow source add "$EDA/workflows" --name eda
hmz flow install @eda/daily_meeting --version current
```

The two engine workflows give engineers full access and reviewers read-only
access without networking. Task review and the daily meeting run without
a sandbox. Use an account with access only to the project resources.

## Tests

Use Python 3.13 with Humanize, pytest, pytest-asyncio, PyTorch, NumPy
and safetensors. The tests use simulated agents and temporary Git repositories.

```sh
cd "$EDA"
python -m pytest
```
