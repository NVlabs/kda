# Optimize the Gated DeltaNet-2 backward kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement a Gated DeltaNet-2 (GDN2, chunked delta rule with channel-wise erase
and write gates) training backward kernel in {language.objective} and make it as fast as
possible across the full workload set, with every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

The backward pass of a GDN2 layer, with the recurrence

    S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_(t-1) + k_t (w_t * v_t)^T

on the per-head state `S [128,128]`, where `b` is the channel-wise erase gate
on the key axis and `w` the channel-wise write gate on the value axis. It
differentiates through q/k L2 normalization and the chunk-local cumulative sum
of the log-decay `g`, using the supplied saved activations. Each sequence starts
from its supplied random initial state, which is a constant: no initial-state
gradient and no final-state output or gradient. No forward or autograd graph is
executed by input generation, the reference, the baseline, or the candidate.
Activation recomputation inside the low-level backward pipeline remains part of
backward. H is 16; head size 128. Source:
[NVlabs/GatedDeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2) and FLA
`fla.ops.gdn2`.

## Interface

`repo/solution/kernel.py` must expose

    run(q, q_rstd, k, k_rstd, v, g, b, w, Aqk, Akk, scale, initial_state,
        cu_seqlens, chunk_indices, grad_out)

returning `(dq, dk, dv, dg, db, dw)`. Gradients are bf16 except fp32 `dg`. Each
returned gradient must be a contiguous owning tensor, not a view into an input
or workspace.

The inputs are backward inputs and saved activations, generated directly
without executing a forward graph: normalized bf16 `q/k [1,T,16,128]`, fp32
flattened `q_rstd/k_rstd [T*16]`, bf16 `v/grad_out [1,T,16,128]`, fp32
channel log-decay `g [1,T,16,128]`, bf16 gates `b/w [1,T,16,128]` (already
activated), saved bf16 causal matrices `Aqk/Akk [1,T,16,64]`, python float
`scale`, fp32 `initial_state [num_seqs,16,128,128]`, and optional int64
`cu_seqlens` and `chunk_indices`. The kernel may import sibling files inside
`repo/solution/`. `repo/baseline_kernels/gdn2_backward.py` spells out the same
ABI.

## Workloads and scoring

Three packed-varlen workloads, all with `T=8192`, `H=16`, `K=V=128`, and chunk
size 64:

| Workload | Sequences | Chunks | `initial_state` | Varlen metadata |
| --- | --- | ---: | --- | --- |
| `fixed` | `[8192]` | 128 | `[1,16,128,128]` | both `None` |
| `mixed_varlen` | `[1300,547,2048,963,271,3063]` | 131 | `[6,16,128,128]` | `cu_seqlens [7]`, `chunk_indices [131,2]` |
| `uniform_varlen` | `[1024]*8` | 128 | `[8,16,128,128]` | `cu_seqlens [9]`, `chunk_indices [128,2]` |

All three workloads are classified "large". Every floating-point input is
synthesized from a seeded RNG. `q/k` are exactly L2-normalized per head-dim
vector (like real saved activations), `Aqk/Akk` obey per-sequence chunk-causal
layout, and `Akk` has a unit diagonal to keep the saved recurrence stable.

Speed is the geomean speedup over all workloads against FLA's native,
graph-free Triton low-level GDN2 backward pipeline, executed live on every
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

Iterate with `--fast` (the single 8192-token sequence). `solution/kernel.py`
must pass the official judge, which you run with

    bash scripts/commit_and_submit.sh gdn2_backward solution/kernel.py

The benchmark, commit and profiling policy is in `repo/AGENTS.md`.
