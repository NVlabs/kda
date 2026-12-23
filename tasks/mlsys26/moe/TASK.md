# Optimize the FP8 block-scale DeepSeek-V3 MoE kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement an FP8 block-scale MoE kernel with fused DeepSeek-V3 sigmoid routing
in {language.objective} and make it as fast as possible across the full workload set, with
every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

Fused no-aux-loss DeepSeek-V3/R1 routing (sigmoid scores, group top-k)
followed by FP8 block-scale grouped GEMM + SwiGLU + down-projection and
weighted combine.

## Interface

`repo/solution/kernel.py` must expose `run(...)` with the signature of
`repo/baseline_kernels/moe.py` — routing logits/bias, fp8 (e4m3) block-scale
(128) hidden states and GEMM weights, top_k=8, n_group=8, topk_group=4, 256
global / 32 local experts, hidden 7168, intermediate 2048, SwiGLU, bf16
output. It may import sibling files inside `repo/solution/`.
`repo/baseline_kernels/moe.py` shows the exact interface by wrapping the
flashinfer baseline (`trtllm_fp8_block_scale_moe`), and
`repo/dataset/task/workloads/definition.json` contains the operator definition
and pure-PyTorch reference.

## Workloads and scoring

19 official workloads (seq_len 1..14107, real captured routing logits/bias
fetched via `python -m kda.datasets fetch moe-fp8-block-scale` per
`repo/dataset/task/manifest.json`) plus 1 large synthetic workload (seq_len
32768), split into two size classes, large and small. Every workload times the
flashinfer baseline live.

Speed is reported as three geomean speedups vs the flashinfer baseline — all,
large, and small — and you should optimize all three simultaneously.
The judge checks the 19 official workloads against the PyTorch reference
and the 32,768-token synthetic workload against FlashInfer. On each
workload, at least 99% of elements must meet the absolute tolerance of
0.05 or the relative tolerance of 0.15. The output's relative L2 error
must be at most 0.25.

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
