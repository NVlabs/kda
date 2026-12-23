# Optimize the Gated Delta Net prefill kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement a Gated Delta Net (chunked gated delta rule) prefill kernel in
{language.objective} and make it as fast as possible across the full workload set, with
every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

Qwen3-Next linear-attention prefill: chunked gated delta rule with grouped
value heads (4 q/k heads, 8 v heads, head size 128), varlen sequences,
per-sequence initial state.

## Interface

`repo/solution/kernel.py` must expose

    run(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, max_seq_len)

with varlen bf16 q/k `[T,4,128]`, v `[T,8,128]`, fp32 initial state
`[N,8,128,128]` (k-last layout), per-head decay parameters and
`cu_seqlens[N+1]`. The last argument `max_seq_len` is a Python integer
equal to the largest difference between consecutive offsets. The host passes
it to both the baseline and candidate. Use it for launch configuration
without synchronizing the GPU. The kernel may import sibling files inside
`repo/solution/`. `repo/baseline_kernels/gdn_prefill.py` shows the exact
interface by wrapping the flashinfer baseline (SM100 CuTe-DSL
`chunk_gated_delta_rule`), and `repo/dataset/task/workloads/definition.json`
contains the operator definition and reference specification.

## Workloads and scoring

30 varlen workloads, shape-stratified by `size_class`: 18 large and 12 small
(total_seq_len 30..8192, num_seqs 1..57 — large: T 4124..8192, N 2..57; small:
T 30..3999, N 1..13), with real captured `cu_seqlens` and values synthesized
from a seeded RNG.

Speed is reported as three geomean speedups vs the flashinfer baseline — all,
large, and small — and you should optimize all three simultaneously.
Correctness is the only pass/fail: it is checked against the embedded
flashinfer baseline, atol=rtol=1e-2, all elements must match.

## Rules (binding)

- The kernel must be as self-contained as possible. {language.authoring_scope}
- You must not call pre-existing kernels — in particular no precompiled binary
  artifacts (cubins, prebuilt libraries, downloaded kernels). The staged
  baseline is for reading the interface and semantics only: your kernel must
  not call it, nor flashinfer, nor any prebuilt kernel.
{language.language_rule}
- The PyTorch reference is a numerical reference only; speedups are always
  computed against the flashinfer baseline.

Iterate with `--fast` (a size-balanced dev subset of 2 small + 2 large
workloads, covering both the launch-overhead and the compute-bound regime);
submit real progress with
`bash scripts/commit_and_submit.sh solution/kernel.py`. The benchmark, commit
and profiling policy is in `repo/AGENTS.md`.
