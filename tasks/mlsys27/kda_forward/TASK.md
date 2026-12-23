# Optimize the Kimi Delta Attention forward kernel on NVIDIA Blackwell ({language.title})

## Objective

Implement a Kimi Delta Attention (KDA, chunked per-channel-gated delta rule)
forward kernel in {language.objective} and make it as fast as possible across the
full workload set, with every workload correct.

    gpu-run --timeout 3600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## The operator

One tensor-parallel rank of Kimi-K3 linear-attention training forward: chunked
delta rule with per-channel (fine-grained) gating. q/k are L2-normalized
in-kernel, the per-channel log-decay gate is computed in-kernel with K3's
bounded form `-5.0 * sigmoid(exp(A_log) * (g + dt_bias))`, beta is
`sigmoid(beta)`, and the state decays channel-wise along K (V-first
recurrent-state layout). Each sequence starts from its supplied initial state
and ends by emitting the state it reached. H is 96 or 64; head size 128.

## Interface

`repo/solution/kernel.py` must expose

    run(q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens)

returning `(output, final_state)`: bf16 `output [1, T, H, 128]` in packed
varlen format (B=1, T=total tokens) and the fp32 final recurrent state
`[num_seqs, H, 128, 128]` in `initial_state`'s V-first layout. Both must be
freshly allocated, contiguous and dense, and no input may be modified in place.

Inputs are bf16 `q/k/v/g [1, T, H, 128]`, bf16 beta logits `beta [1, T, H]`,
fp32 `A_log [H]`, fp32 flattened `dt_bias [H*128]`, python float `scale`
(1/sqrt(128)), fp32 `initial_state [num_seqs, H, 128, 128]`, and `cu_seqlens`
(int64 `[num_seqs+1]` cumulative offsets, or `None` for a single sequence).
The kernel may import sibling files inside `repo/solution/`.
`repo/baseline_kernels/kda_forward.py` spells out the same ABI.

The judge checks and times `run` directly. Do one-time compilation during
warmup. Compute fresh outputs on every call and join any additional streams
back to the calling stream before returning.

## Workloads and scoring

6 packed-varlen workloads, 3 per head count (H=96 and H=64), all with
total_tokens=8192:

- **fixed**: single sequence of 8192 tokens (`cu_seqlens=None`)
- **mixed_varlen**: 6 sequences of lengths [1300, 547, 2048, 963, 271, 3063]
- **uniform_varlen**: 8 sequences of 1024 tokens each

Values come from a seeded RNG with K3-realistic `A_log`/`dt_bias` distributions;
initial states are fp32 Gaussian values scaled by 0.25. All 6 are classified
"large".

Speed is the geomean speedup over the 6 timed workloads against FlashKDA's fused
CUTLASS forward, executed live on every workload. FlashKDA (main 7afb9f4, fp32
substitution inverse) passes every official workload and synthetic stress probe,
though on the 8183-token real-workload probe below its bf16 recurrent state is
3.4-3.7% off in relative L2 and fails the 3% gate (so a full run of the shipped
`baseline.py` stops in Stage 2; FLA's fp32-state reference passes every workload
and probe).
Correctness is the only pass/fail: both returned tensors must match the FLA
Triton reference in every element (an element fails when its error exceeds
both half of the tensor's RMS and 5% of its own reference magnitude) with a
relative L2 error of at most 0.03 per tensor and workload.

Ten untimed **stress probes** run alongside the workloads (`h64-saturated`,
`h96-saturated`, `h64-strong`, `h96-strong`, `h64-mixed_depth`, `h96-switch`,
`h64-boundary`, `h96-correlated`, `h64-random_depth`, `h96-random_depth`; 4096
tokens each, packed layouts with partial chunks, a one-token and a one-chunk
sequence). Six push the gates to adversarial depths, up to the bounded form's
limit of 5 nats of decay per token (7.21 bits, 461.7 bits per 64-token chunk);
`boundary` holds every channel at a constant 2.72 bits per token (174 bits per
chunk), a moderate depth where a factorisation that is exact only for
realistic gates already fails; `correlated` repeats one unit key and query for
every token with beta near 0.95 and no decay, where a bf16 power-series
inverse of the intra-chunk system loses its cancellation; `random_depth` draws
`A_log`, `dt_bias`, `g` and the beta logits standard normal, the input recipe
of FLA's own KDA tests, so the channels of one head span every depth from no
decay to saturation. Two short **exact probes** (`h64-random_depth-exact` over
eight sequences of 1 to 129 tokens, `h96-correlated-exact` over 65, 321 and 96
tokens) are checked against an fp64 token-by-token recurrence of the operator
definition instead of FLA, so their verdict depends on no production kernel.
Both tensors must pass the same tolerance on every probe, except that the two
`correlated` probes, ill-conditioned by construction (every state entry is a
sum of 64 residuals per chunk, each larger than the sum, so bf16 operands alone
cost the FLA reference 2% of relative L2 against the fp64 recurrence), only
reject elements off by more than the tensor's RMS and a relative L2 above
0.15. They never enter the geomean. A failed workload comes back with
per-tensor statistics and the failing fraction per token position, chunk
position and channel decay depth, so the failing regime is visible; the private
holdout probes the same regimes with secret parameters and answers pass or fail
only.

Five untimed **real-workload probes** replay what Kimi-Linear-48B-A3B-Instruct's
KDA layers handed to `chunk_kda` while prefilling GSM8K and MATH-500 prompts
(dataset `kda-forward`, `repo/dataset/task/manifest.json`): an 8183-token
single sequence with 96 heads, two packed varlen batches of 32 prompts, the tail
of a 4094-token sequence started from the real recurrent state of its head, and
an 8-shot prompt checked against the fp64 recurrence. Heads of different layers
are stacked to reach 64 and 96 heads; the softplus gate of that model is
re-expressed as the K3 gate with `A_log = dt_bias = 0`, exact inside 5 nats per
token. Their learned gates decay far deeper than the synthetic workloads (per
64-token chunk p90 about 130 bits, p99 about 600) and beta sits near one for a
quarter to a half of the tokens. The same tolerance applies. FlashKDA, the
speed reference, is not held to it: on the 8183-token probe its bf16 recurrent
state is 3.4-3.7% off in relative L2 and fails the 3% gate.

## Rules (binding)

- The kernel must be as self-contained as possible. {language.authoring_scope}
- You must not call pre-existing kernels — in particular no precompiled binary
  artifacts (cubins, prebuilt libraries, downloaded kernels). The staged
  baseline is for reading the ABI and semantics only.
{language.language_rule}
- The PyTorch reference is a numerical reference only; speedups are always
  computed against the baseline.
- Shape-based routing and specialization are allowed, but the full computation
  must remain correct for all valid inputs, including unlisted shapes and
  sequence layouts and gates anywhere in the bounded form's range (up to 5 nats
  of decay per token).

Iterate with `--fast` (H=96 and H=64 fixed). `solution/kernel.py` must pass the
official judge, which you run with

    bash scripts/commit_and_submit.sh kda_forward solution/kernel.py

The benchmark, commit and profiling policy is in `repo/AGENTS.md`.
