# Export a CuTe DSL kernel

Use `kda.export` to package an accepted submission for Hugging Face.
It checks the submission ID, task, cell and source digest against the
judge's ledger, then builds from the submitted archive.

Install `kernel-builder` and `setuptools` on the host. The exporter
supports Python sources and JSON data. Native CUDA or C++ sources
require a separate build.

## Configure the package

Save the following settings in `release.toml`. Set the license and GPU
architectures for your kernel. File paths are relative to this file.

```toml
repo_id = "your-org/your-kernel"
version = 1
license = "apache-2.0"
license_file = "LICENSE.txt"
cuda_capabilities = ["10.0"]
python_depends = ["nvidia-cutlass-dsl"]
readme_file = "CARD.md"
```

Omit `readme_file` to generate a kernel card.

## Build and test

Set `run` to the experiment directory. Choose an accepted row in
`$run/.judge/ledger.csv` and set `token` and `id` to its `cell` and
`submission_id`. Choose a fresh output directory.

```sh
submissions="$run/.judge/cells/$token/transport/submissions"
output="$run/exports/$id"
uv run python -m kda.export \
  --submission-dir "$submissions/$token/$id" \
  --ledger "$run/.judge/ledger.csv" \
  --config release.toml --output "$output"
```

The exporter writes the builder project to `source/` and the package
to `hub/`. Set `output` to the same directory in Python. On the target
GPU, test `kernel.run` with the task's inputs, repeated calls, streams
and CUDA Graphs.

```python
from pathlib import Path
from kernels import get_local_kernel

kernel = get_local_kernel(Path(output) / "hub", trust_remote_code=True)
```

## Publish

After validation, upload the package to the repository and version
specified in `release.toml`.

```sh
kernel-builder upload "$output/hub" \
  --repo-id your-org/your-kernel --repo-type kernel --branch v1
```

Consumers can load that version with `get_kernel`.

```python
from kernels import get_kernel

kernel = get_kernel("your-org/your-kernel", version=1, trust_remote_code=True)
```
