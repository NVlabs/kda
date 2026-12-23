# Optimize `sparse_mla_prefill_h64_d512` ({language.title})

## Objective

Implement the operator below in {language.objective} and make it as fast as
possible while preserving correctness on every real workload.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

Sparse Multi-head Latent Attention for prefill, with BF16 Q and a BF16 latent workspace. K and V are the same latent vector. Each query has its own sparse index list and length; visibility is fully specified by these inputs, with no additional causal mask. One softmax includes all valid selected slots and a per-head zero-value sink. Queries with no selected keys return zero. Cache dequantization, index selection, Q normalization/rotary embedding and output projection are outside this operator.

Inputs:

- `Q`: BF16, `[M, 64, 512]`
- `KV`: BF16, `[Nkv, 1, 512]`
- `indices`: int32, `[M, 1, TopK]` — Physical workspace indices; -1 or indices >= Nkv are ignored.
- `topk_length`: int32, `[M]` — Only slots before this per-query length are considered.
- `attn_sink`: FP32, `[64]` — Per-head zero-value sink logit; -inf disables, +inf forces zero output.
- `sm_scale`: FP32, `scalar` — Model default 1/sqrt(512).

Outputs:

- `O`: BF16, `[M, 64, 512]`

The definition, with its PyTorch reference, is
`repo/dataset/task/definition.json`.

## Interface

`repo/solution/kernel.py` must expose

    run(Q, KV, indices, topk_length, attn_sink, sm_scale)

returning `O` in this order, with the dtypes and shapes above, as dense
tensors. It may import sibling files from `repo/solution/`. The judge checks and times `run` directly.

`repo/baseline_kernels/sparse_mla_prefill_h64_d512.py` is the baseline: SGLang's own implementation
of this operator at the commit the workloads were captured with. It shows the
callable contract and is the starting point.

## Workloads and scoring

10 real workloads captured from SGLang serving DeepSeek-V4.1-Flash with prefill
chunks of up to 16384 tokens (`M` 128–16384, `Nkv` 256–497471, `TopK` 128 for two windowed
layers and 640 for eight compressed ones), read from the `sparse-mla-prefill` dataset
(`python -m kda.datasets fetch sparse-mla-prefill` on the host). Every workload must match the definition's reference
within its source definition's tolerance in the `members` of `repo/dataset/task/trace.json`; each timed
workload's speedup is the live SGLang baseline's time over the candidate's.
`--fast` runs at most ten `dev` workloads covering every source definition, with fewer timing repetitions. The full suite retains each source definition's tolerance and UUID; the per-workload report identifies rows as `<source definition>:<full UUID>`.

## Rules (binding)

- Compute every output on every call; do not cache outputs between calls or
  special-case workload UUIDs or tensor contents. Shape-based dispatch is allowed.
- Do not call the staged baseline, SGLang, or another prebuilt implementation
  of this operator; the baseline is for reading the contract only.
- Do not read the dataset or any file other than your own sources at run time.
- The kernel must be as self-contained as possible. {language.authoring_scope}
{language.language_rule}

Iterate with `--fast`. `solution/kernel.py` must pass the official judge, which
you run with

    bash scripts/commit_and_submit.sh \
      sparse_mla_prefill_h64_d512 solution/kernel.py

The benchmark, commit and profiling policy is in `repo/AGENTS.md`.
