# Optimize `mixed_mla_decode_h64_d512_k8128_k4512` ({language.title})

## Objective

Implement the operator below in {language.objective} and make it as fast as
possible while preserving correctness on every real workload.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

Single-token mixed FP8/FP4 sparse Multi-head Latent Attention. Fixed 128 sliding-window FP8 slots plus 512 compressed FP4 slots, padded by -1. K and V share each decoded latent. A single softmax includes both caches and the sink. No selected keys returns zero. Each physical page stores all payload rows followed by all scale rows. FP8 token: 512 E4M3 bytes + 16 E8M0 scales (groups of 32). FP4 record: 256 low-nibble-first E2M1 bytes + 32 E4M3 scales (groups of 16). Q normalization/rotary embedding, cache writes and output transforms are outside this op.

Inputs:

- `Q`: BF16, `[B, 1, 64, 512]`
- `KV8`: int8, `[N8, P8, 1, 528]` — Raw FP8 pages: P8*512 payload bytes followed by P8*16 scale bytes; the last axis is a nominal byte-count view.
- `KV4`: int8, `[N4, P4, 1, 288]` — Raw FP4 pages: P4*256 payload bytes followed by P4*32 scale bytes; the last axis is a nominal byte-count view.
- `indices8`: int32, `[B, 1, 128]` — Unique physical flattened indices; -1 padding.
- `indices4`: int32, `[B, 1, 512]` — Unique physical flattened indices; -1 padding.
- `attn_sink`: FP32, `[64]` — Per-head zero-value sink logit; -inf disables, +inf forces zero output.
- `sm_scale`: FP32, `scalar` — Model default 1/sqrt(512).

Outputs:

- `O`: BF16, `[B, 1, 64, 512]`

The definition, with its PyTorch reference, is
`repo/dataset/task/definition.json`.

## Interface

`repo/solution/kernel.py` must expose

    run(Q, KV8, KV4, indices8, indices4, attn_sink, sm_scale)

returning `O` in this order, with the dtypes and shapes above, as dense
tensors. It may import sibling files from `repo/solution/`. The judge checks and times `run` directly.

`repo/baseline_kernels/mixed_mla_decode_h64_d512_k8128_k4512.py` is the baseline: SGLang's own implementation
of this operator at the commit the workloads were captured with. It shows the
callable contract and is the starting point. This benchmark includes computing
both effective lengths and the split schedule for each call. A serving engine
can share that schedule across layers, so the timing covers a different scope.

## Workloads and scoring

10 real workloads captured from SGLang serving DeepSeek-V4.1-Flash on
single-user request shapes (`B` 1–8, six of them `B` 1 at contexts of 181 to 552,886
tokens; `N8` 1–8, `P8` 256, `N4` 1–403, `P4` 128), read from the `mixed-mla-decode` dataset
(`python -m kda.datasets fetch mixed-mla-decode` on the host). Every workload must match the definition's reference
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
      mixed_mla_decode_h64_d512_k8128_k4512 solution/kernel.py

The benchmark, commit and profiling policy is in `repo/AGENTS.md`.
