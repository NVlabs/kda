# Optimize the Kimi Delta Attention backward kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement a Kimi Delta Attention (KDA, chunked per-channel-gated delta rule)
training backward kernel in {language.objective} and make it as fast as possible across
the full workload set, with every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

The backward pass of one tensor-parallel rank of Kimi-K3 linear-attention
training. It differentiates through q/k L2 normalization, the bounded gate
`-5.0 * sigmoid(exp(A_log) * (g + dt_bias))`, and `beta = sigmoid(beta)`
using the supplied saved activations. Each sequence starts from its supplied
random initial state, which is a constant: no initial-state gradient and no
final-state output or gradient. No forward or autograd graph is executed by
input generation, the reference, the baseline, or the candidate. Activation
recomputation inside the low-level backward pipeline remains part of
backward. H is 96 or 64; head size 128.

## Interface

`repo/solution/kernel.py` must expose

    run(q, q_rstd, k, k_rstd, v, g, beta_raw, beta, Aqk, Akk, A_log,
        dt_bias, scale, initial_state, cu_seqlens, chunk_indices, grad_out)

returning `(dq, dk, dv, dg, dbeta, dA_log, ddt_bias)`. Gradients are bf16
except fp32 `dA_log` and `ddt_bias`. Each returned gradient must be a
contiguous owning tensor, not a view into an input or workspace.

The inputs are backward inputs and saved activations, generated directly
without executing a forward graph: normalized bf16 `q/k [1,T,H,128]`, fp32
flattened `q_rstd/k_rstd [T*H]`, bf16 `v/g/grad_out [1,T,H,128]`, raw bf16
`beta_raw [1,T,H]`, post-sigmoid fp32 `beta [1,T,H]`, saved bf16 causal
matrices `Aqk/Akk [1,T,H,64]`, fp32 `A_log [H]`, fp32 flattened
`dt_bias [H*128]`, python float `scale`, fp32
`initial_state [num_seqs,H,128,128]`, and optional int64 `cu_seqlens` and
`chunk_indices`. The kernel may import sibling files inside `repo/solution/`.
`repo/baseline_kernels/kda_backward.py` spells out the same ABI.

## Workloads and scoring

Six packed-varlen workloads, all with `T=8192`, `K=V=128`, and chunk size 64:

| Workload | H | Sequences | Chunks | `initial_state` | Varlen metadata |
| --- | ---: | --- | ---: | --- | --- |
| `h96-fixed` | 96 | `[8192]` | 128 | `[1,96,128,128]` | both `None` |
| `h96-mixed_varlen` | 96 | `[1300,547,2048,963,271,3063]` | 131 | `[6,96,128,128]` | `cu_seqlens [7]`, `chunk_indices [131,2]` |
| `h96-uniform_varlen` | 96 | `[1024]*8` | 128 | `[8,96,128,128]` | `cu_seqlens [9]`, `chunk_indices [128,2]` |
| `h64-fixed` | 64 | `[8192]` | 128 | `[1,64,128,128]` | both `None` |
| `h64-mixed_varlen` | 64 | `[1300,547,2048,963,271,3063]` | 131 | `[6,64,128,128]` | `cu_seqlens [7]`, `chunk_indices [131,2]` |
| `h64-uniform_varlen` | 64 | `[1024]*8` | 128 | `[8,64,128,128]` | `cu_seqlens [9]`, `chunk_indices [128,2]` |

For H=96, token tensors are `[1,8192,96,128]`, rstd tensors are `[786432]`,
and `Aqk/Akk` are `[1,8192,96,64]`. For H=64 these shapes are respectively
`[1,8192,64,128]`, `[524288]`, and `[1,8192,64,64]`.

All six workloads are classified "large". Every floating-point input is
synthesized from a seeded RNG. `q/k` are exactly L2-normalized per head-dim
vector (like real saved activations), `beta = sigmoid(beta_raw)`, `Aqk/Akk`
obey per-sequence chunk-causal layout, and `Akk` has a unit diagonal to keep
the saved recurrence stable.

Speed is the geomean speedup over all workloads against FLA's native,
graph-free Triton low-level KDA backward pipeline, executed live on every
workload; it is also the shipped baseline solution, so a baseline run scores
~1.0x. Correctness is the only pass/fail: it uses the same low-level FLA
backward as reference. An element fails when its error exceeds both a tenth of
its gradient's RMS and 2% of its own reference magnitude; at least 99.9% of
elements must not fail, and every gradient's relative L2 error must be at most
0.03, per workload.

## Rules (binding)

- The kernel must be as self-contained as possible. {language.authoring_scope}
- You must not call pre-existing kernels — in particular no precompiled binary
  artifacts (cubins, prebuilt libraries, downloaded kernels). The staged
  baseline is for reading the ABI and semantics only: your kernel must not
  call it, nor any prebuilt kernel.
{language.language_rule}
- The trusted FLA reference is numerical only; speedups are always computed
  against the baseline.
- Shape-based routing and specialization are allowed, but the full computation
  must remain correct for all valid inputs, including unlisted shapes and
  sequence layouts.

Iterate with `--fast` (H=96 and H=64 fixed). `solution/kernel.py` must pass the
official judge, which you run with

    bash scripts/commit_and_submit.sh kda_backward solution/kernel.py

The benchmark, commit and profiling policy is in `repo/AGENTS.md`.
