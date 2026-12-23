# Datasets

Keep large tensors outside the task folder. Each task pins the files it
uses in a manifest, so multiple experiments can share one verified copy.

## Fetch data

Run `fetch` on the GPU host. Select a task by name or by the path to
its directory. The command downloads both public and judge-only datasets.

```sh
uv run python -m kda.datasets list
uv run python -m kda.datasets fetch --task kda_forward
uv run python -m kda.datasets verify --task kda_forward
```

For an external task, use `--task ../my-tasks/my_attention` or
`--tasks-dir ../my-tasks --task my_attention`. To fetch a single dataset,
pass its name directly, as in `uv run python -m kda.datasets fetch kda-forward`.

| Built-in task | Dataset | Inputs |
| --- | --- | --- |
| [MoE](../tasks/mlsys26/moe/manifest.json) | `moe-fp8-block-scale` | DeepSeek-V3 routing tensors |
| [Kimi Delta Attention forward](../tasks/mlsys27/kda_forward/manifest.json) | `kda-forward` | Kimi Linear prefill activations |
| [Sparse MLA prefill](../tasks/mlsys27/sparse_mla_prefill_h64_d512/manifest.json) | `sparse-mla-prefill` | SGLang prefill traces |
| [Mixed MLA decode](../tasks/mlsys27/mixed_mla_decode_h64_d512_k8128_k4512/manifest.json) | `mixed-mla-decode` | SGLang decode traces |

`fetch` checks file sizes and SHA-256 digests, then records the revision
in `datasets/<name>/.ready`. You can link `datasets/` to shared storage.
Give each revision or subset its own name. Fetching files keeps existing
files in the same directory.

For [Slurm and KCoral](backends.md#remote-gpus), pass the worker's data
directory with `--remote-datasets-dir` or set `remote_datasets_root` in
`slurm.json`. The controller needs the task definition and manifests.

## Add a dataset to a task

1. List its name under `datasets` in `task.toml`. Put the manifest in
   `manifest.json` or `manifests/<name>.json` for multiple datasets.
2. Set `name`, `repo_id`, `repo_type`, `revision` and `folder`. Under
   `files`, record each relative path with its `size` and `sha256`.
3. Read files with `dataset_root(name)` in a script, or set `dataset`
   in [`trace.json`](trace-tasks.md).

For private inputs, use `judge_datasets` with separate names, files and
manifests under `manifests/`. Docker and Slurm development jobs mount only
public task datasets. Native, dedicated and KCoral jobs may see the full
dataset directory. Check host permissions before using private data.

## Kimi Delta Attention example

The [forward task](../tasks/mlsys27/kda_forward/eval.py) checks five
untimed captures from GSM8K and MATH-500. They cover single sequences,
packed batches and a sequence resumed from its recurrent state.
FLA Triton and an FP64 recurrence provide the correctness references.
FlashKDA supplies the timing baseline.
