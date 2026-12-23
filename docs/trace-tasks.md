# Trace tasks

Use the [trace judge](../src/kda/harness/trace_judge.py) when your
operator already has a FlashInfer Trace definition and workload files.
Create an [external task folder](creating-tasks.md) and add these settings
to `task.toml`.

```toml
[eval]
runner = "trace"
entry = "trace.json"
prewarm = true
```

## `trace.json` config fields

Use paths relative to the task directory. The [sparse MLA prefill
configuration](../tasks/mlsys27/sparse_mla_prefill_h64_d512/trace.json)
shows a complete example.

| Field | What to supply |
| --- | --- |
| `name`, `definition` | Benchmark name and operator definition file with the reference implementation |
| `workloads` | Public JSONL files. The judge also reads matching `*.hidden.jsonl` files. |
| `baseline` | `{"module": "baseline.py"}` or `{"solution": "solution.json"}` |
| `dataset` | Name from the [dataset manifest](kda-forward-real-workloads.md) for captured inputs |
| `inputs` | Optional sampling rules for random inputs |
| `group_axis` | Axis used to group results |
| `dev` | Workload IDs for `--dev` and `--fast` |
| `timing` | `warmup`, `iters`, `trials`, optional `placements` and `mode` |
| `rebind` | How to change captured inputs for replay checks |

## Check outputs

The candidate exposes `run(*inputs)`. The judge checks the number, shape
and dtype of the returned tensors. Set `contiguous_outputs` to `true` when
the caller requires contiguous storage.

Choose an accuracy policy for the task.

- `tolerance` specifies `atol` and `rtol`. By default, `atol` multiplies the
  [reference RMS](kernel-acceptance.md#how-to-read-the-bounds) of each output.
  Set `"scale_atol_by_rms": false` for a fixed absolute tolerance.
  `comparison` and `required_matched_ratio` control how elements pass.
- `outputs` assigns a [verifier](designing-judges.md#2-check-each-output)
  to each named output. Use `"use_definition_acceptance": true` to read
  policies from the definition.
- `members` sets tolerances by `source_definition`. A workload can override
  its member's tolerance. Neither changes an explicit `outputs` policy.
- `verify` names a Python file that exports `VERIFIER` or
  `build_verifier(definition, config)`.

For stress tests, set `"suite": "stress"` and `"timed": false` on the row.
Add `holdout.py` for private checks. When [scoring on hidden shapes](designing-judges.md#5-scoring-on-hidden-shapes),
you can set a positive `weight` for each timed private row. The default is 1.

## Timing and replay

The default [timing mode](creating-tasks.md#timing-mode) replays a CUDA Graph.
Eager timing requires a module baseline and a rebind rule for deterministic
file inputs. Set `placements` to average measurements across fresh allocations. With `prewarm = true`, the judge
prepares the reference and baseline caches before the first evaluation.

For fixed inputs, use `rebind` to check that the kernel recomputes its
outputs. Use `"sign"` to flip floating-point signs, `"roll"` to shift
rows or `{"xor": 128, "payload": 512}` to change packed bytes while
preserving the scales.

## SGLang examples

Both tasks use [`kda:sglang`](../runtimes/Dockerfile.sglang) and CUDA Graph timing.

| Task | What to inspect |
| --- | --- |
| [Sparse MLA prefill](../tasks/mlsys27/sparse_mla_prefill_h64_d512/) | Per-member tolerances for two Top-K settings |
| [Mixed MLA decode](../tasks/mlsys27/mixed_mla_decode_h64_d512_k8128_k4512/) | FP8 and FP4 payload perturbations and the split schedule computed inside `run` |

[Build the SGLang image](getting-started.md#optional-images) and fetch the
task's data before launching it.

```sh
uv run python -m kda.datasets fetch --task sparse_mla_prefill_h64_d512
uv run python launcher/stage_cells.py experiments/mla s1 \
  sparse_mla_prefill_h64_d512 --gpu b300 --gpus 0
```

To optimize one shape, follow the
[single-shape task guide](creating-tasks.md#single-shape-tasks).
