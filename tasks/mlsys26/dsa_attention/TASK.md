# Optimize the DeepSeek-V3.2 sparse MLA decode (DSA) kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement a DSA sparse MLA decode attention kernel in {language.objective} and make it as
fast as possible across the full workload set, with every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

Per query token, gather the valid (non -1) sparse KV entries, compute
softmax((q_nope @ Kc^T + q_pe @ Kp^T) * sm_scale) @ Kc over them, and output
the 512-dim compressed values per head.

## Interface

`repo/solution/kernel.py` must expose

    run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, max_seq_len)

with bf16 q_nope `[T,16,512]`, q_pe `[T,16,64]`, paged caches `[P,64,512]` /
`[P,64,64]` (page_size 64), int32 `sparse_indices [T,2048]` of token-level
indices into the flattened cache with -1 padding and bf16 output `[T,16,512]`.
The host passes `max_seq_len` as a Python integer, the maximum number of
valid indices in any row of this batch. Compute the individual row lengths
inside `run` if needed.
It may import sibling files inside `repo/solution/`.
`repo/baseline_kernels/dsa_attention.py` shows the exact interface by wrapping
the flashinfer baseline (`trtllm_batch_decode_with_kv_cache_mla`,
sparse_mla_top_k=2048), and `repo/dataset/task/workloads/definition.json`
contains the operator definition and reference specification.

## Workloads and scoring

23 official workloads (num_tokens 1..8, 8462 pages, REAL captured
sparse_indices — most tokens have only tens to a few hundred valid (non -1)
indices, so the per-token work is tiny) plus 7 synthetic workloads
(num_tokens 8..256, up to 32768 pages, dense random indices). Workloads are
split into two size classes: large (num_tokens >= 16 or num_pages >= 16384)
and small.

Speed is reported as three geomean speedups vs the flashinfer baseline — all,
large, and small. The score is the large geomean, so the six synthetic
workloads with num_tokens >= 16 or 32768 pages set it. The other 24 (the 23
official ones and one synthetic) are small: they do not set the score, but they
are still timed and reported, and every workload counts for correctness. The
baseline is timed live and is also the correctness oracle; correctness is the
only pass/fail (atol=rtol=1e-2, at least 99.9% of elements must match). The
baseline is a general-purpose MLA decode kernel and carries substantial fixed
launch cost at the tiny official batch sizes, which dominate the all
and small geomeans.
The baseline's timed cost includes combining the separate compressed-KV and
RoPE caches into the layout its kernel requires, so a candidate that consumes
the native separate caches directly is credited for avoiding that work.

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
