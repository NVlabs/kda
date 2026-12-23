---
name: engine-checklist
description: >-
  Checklist for shipping a performance change to a multi-GPU LLM inference engine (CUDA graphs, TP/EP MoE,
  speculative decoding) and proving it lossless. Covers what steady-state benchmarks miss (inference-time
  JIT, untested fast paths and silent fallbacks, context-limit and full-KV-pool shapes, kernels sharing the
  GPU (too few free SMs, neighbor interference), cross-rank divergence and hangs, host costs, peak memory)
  and how to validate (noise floors, top-K KL, FP64 benches, injection tests). Use before shipping an engine
  change, integrating a kernel that passed a stand-alone judge, writing a KL / precision / bitwise test, or
  chasing a hang or silent wrong output. Not for: traces (engine-profiling), engine design (engine-design),
  kernels (KDA hardware and kernel profiling skills).
---
# Engine checklist: shipping an inference-engine change and proving it lossless

Only what steady-state benchmarks and accuracy checks tend to miss. The checks apply to any engine with a scheduler loop, multi-GPU collectives and CUDA graphs; the examples come from one multi-GPU SGLang deployment (`cases.md` has the details, `reference/sglang.md` the code map). **Baseline** = the engine without the change; **teacher-forced KL** = append a recorded output to the prompt, prefill once with input logprobs, compare top-K logprobs of two engines.

| File | When to read |
|---|---|
| `cases.md` | the incident, numbers and fix behind a check ("case N") |
| `reference/lossless-validation.md` | writing or reviewing a KL / precision / bitwise / injection test |
| `reference/sglang.md` | example code map: where each check lives in SGLang v0.5.23 |
| `tools/README.md` | ready-made test tools |

Principles:
- **Account by lifecycle phase** (startup, first request, first occurrence of each shape, steady state, shutdown); steady-state numbers say nothing about the rest.
- **Never amortize one-time costs**: one rank's stall makes every rank wait at the next collective, but "µs per step", "median over runs" and "second pass only" all price it at zero (case 1).
- **A test must show it ran the changed path and that it can fail** (§2, 7.8).
- **Report every objective and protected metric per kind of request**: throughput, inter-token latency (ITL) p90, TTFT p50 / p90 by first turn or follow-up × context length, KV pool size. A throughput change can worsen follow-up TTFT (`engine-design` 4.6); a TTFT change can cost ITL or KV.

## 1. Inference-time JIT and lazy loading

**1.1 Treat "no compiles and no lazy loads after ready" as an invariant**, even when the estimated gain looks tiny: one Triton compile stalled every GPU for 180 ms (case 1). Sources:
- Triton specializes on per-batch scalars (`do_not_specialize`) and pointer alignment (`do_not_specialize_on_alignment`); each `constexpr` value compiles separately; `JITFunction.warmup()` compiles but does not load, so the first real launch still blocks (case 3).
- cuBLASLt loads a kernel on the first call per new (M, N, K), and `cuKernelSetAttribute` waits for the GPU to drain: sweep every M at startup, large to small (cases 2, 3). It writes nothing to the cache directory, so an unchanged cache proves nothing; probe at the driver level (case 4; `engine-profiling` §8).
- NVRTC or other JIT-compiled modules, lazy imports, the first symmetric-memory rendezvous or eager collective.

**1.2 A cold-start test must be truly cold**: a fresh container, and nothing sent before timing but what the real client sends (case 4; method and verdict in `engine-profiling` §8).

**1.3 Audit the warmup code itself** (case 5): random ids within `vocab_size`, lengths within the context limit, the widest path (all rows producing logits) so the graph pool is sized right, every mixed-step and verify row count, and its own memory peak (case 3).

## 2. Did the test run the changed code

**2.1 Count hits on every fast path** (tree / chain / mixed / fallback / each kernel branch) and assert each is non-zero; feed your pass / fail checker broken results (missing fields, empty lists, one rank's log missing) and require a non-zero exit (cases 6, 7).

**2.2 Graph merging can be a path that never ran**: a driver or runtime change can switch on graph merging (dedup), moving the graph-pool size with it, and the KV size when KV is sized after capture; after changing a captured kernel, force merging once in a test build (case 8; `engine-design` 5.1).

**2.3 The fast-path enable key may differ from the graph capture key** (e.g. enabled by raw batch size, buffers attached by padded bucket): test a raw size that pads to a bucket without those buffers. After changing buckets, padding or chunk size, count graph-replayed and eager batches in the log: eager fallback can switch the parallel or kernel path (case 9; `engine-design` 4.1).

**2.4 Captured graphs freeze pointers, flags and host-side assumptions.** A runtime switch does not change replay, so both A/B sides may run one path; a host variable summarizing a device buffer (high-water mark, last-written count) goes stale when a replay writes that buffer, and later eager steps trust it (case 12).

**2.5 Speculative decoding: per-request side state and slot reuse.** Side state (e.g. a draft source's token table) must be updated on every commit path (chain, mixed extend, tree falling back to chain, load-back from a host KV tier); audit it against the real token history (case 10). Under overlap scheduling a finished request runs one more verify after its slot went to a new request: review edits to the request → KV-slot table (SGLang `req_to_token`) against that (case 11; `engine-design` 3.1).

**2.6 Count every fallback, on the real checkpoint**: a fast path that hands a layer, shape or weight range back to the baseline path must count and log it at load time (case 36).

**2.7 A stand-alone speedup may not survive in serving**, where the kernel shares SMs, L2, memory bandwidth and power with its neighbors. Bench it beside its real neighbors as a screen; the measurement in the engine decides (case 34; `engine-design` §1.2; `engine-profiling` 4.5, §6).

## 3. Test far beyond the benchmark

**3.1 Run a failure-mode battery on identical requests against the baseline.** The bugs that matter live outside the benchmark's traffic: the only silent wrong output in one final audit sat within a few tokens of the context limit (cases 13, 32). Cover:
- **Lengths**: at the context limit L (from L − draft count − 1 up to the largest admitted input, with outputs pushing input + output to the admitted maximum; verify reads prefix + draft tokens, so a buffer sized to L can clamp), alone and concurrent, graph and eager; just below / above every internal threshold and hard-coded cap (buckets, kernel switch points, chunk size); 1–33-token prompts; short extends on a long cached prefix; full prefix hits.
- **Content**: degenerate prompts (one token repeated 32K–65K times, a repeated phrase, digits, base64) that pile routing onto few experts; out-of-range token ids, which a token-id endpoint may not check (case 16).
- **Memory pressure**: distinct long prompts totalling about the KV pool, and a shrunken pool so retract and swap-out actually run; then resend prefixes for reuse and load-back (case 14).
- **Timing and options**: long prompts arriving during decode, logprob requests joining and leaving, generation ending mid draft block, many tiny requests at once; every sampling parameter, `max_new_tokens` = 1, input logprobs from the start / middle / last position; streams dropped mid-decode and mid-prefill.
- **Other entry points and configs**: the chat endpoint (compare prompt token counts); a tiny dummy-weight model, baseline and change, under flags that exercise the changed paths (e.g. TP 1, a small chunk, mixed steps, the scheduling features you touched), plus a short context and a small vocabulary.

**3.2 Judge the battery against the baseline's noise floor.** Each case reaches its expected outcome, health OK after each group, zero tracebacks and OOMs, peak memory in budget; per-position KL against baseline-vs-baseline with a different batching, where a flagged position triggers a near-tie check and a comparison with a reorder-only control, not a rejection; a fixed fingerprint taken before and after must match (state pollution) (case 32).

**3.3 Take test ranges from admission and buffer limits, not from the corpus; a boundary test that errors is a finding.** List every limit the engine enforces (context, input + output, running requests, graph buckets, chunk caps, draft rows, page-table and buffer widths) and test up to each one, without logprob requests where they switch paths. One test corpus stopped at ~87K tokens against a 131K limit (case 13).

## 4. Cross-rank consistency and hangs

**4.1 Typical hang: all ranks but one wait in a collective; that one is stuck locally.** Suspect divergent routes, a kernel needing all CTAs co-resident without getting them (MPS, PDL early launch, SMs held by other kernels), or a failure handled on one rank only (catch, return None, fall back) while the others wait for the NCCL timeout: allocation, rendezvous and partial-install failures need an all-rank decision. Judge a fix by the fraction of fresh launches that hang, reported separately from a "feature disabled" control; keep user-triggered GPU core dumps (`CUDA_ENABLE_USER_TRIGGERED_COREDUMP`) and every rank's host stacks (cases 17, 18).

**4.2 Synchronization contracts that plain runs never exercise are found by review** (e.g. a cluster-wide sync before any CTA exits): `kernel-to-engine`, step 1.

**4.3 Anything each rank computes alone must consume identical inputs.** A local clock, queue length, pointer alignment or custom logit processor makes ranks forward different token counts or plans (hang or silent wrong output); reduce inputs first (e.g. all-reduce MAX) or broadcast rank 0's decision. Values often agree by accident, and never differ on one GPU (case 18). Verify by logging decisions per rank and delaying one rank (SIGSTOP, one core) (`engine-design` §2).

**4.4 Sync primitives sharing a state word**: if a new and an old barrier share a counter and the old one reads it with the old meaning, expect hangs or early release; simulate the protocol on CPU (reference/lossless-validation.md §9.2; case 18).

**4.5 Test forward progress with few free SMs, positive control included.** For a kernel with a spin, flag or grid-wide wait (and whatever PDL launches early beside it), hold all but a few SMs with resident pressure CTAs and submit the chain: it passes if it finishes, output within the task's rule, while they are still resident; finishing only after release is inconclusive: rerun with a longer deadline. A grid-wide barrier as positive control must start under pressure, stall while it is held, and finish after release (case 33; for a kernel task: `kernel-task-contract` 5.5).

## 5. Host side

**5.1 Count cross-rank CPU collectives per scheduler iteration** (gloo broadcast / all-reduce / all-gather) and inject a few ms per call: low concurrency is sensitive (case 19; `engine-design` §4).

**5.2 Pinned host memory**: near the cgroup limit `cudaHostRegister` reclaims page cache first and startup stalls for minutes; auxiliary pools (a draft model's host KV) may sit outside the host-cache budget; pools are unpinned only on clean exit, so the next launch can find memory still held (case 20).

**5.3 Entry path and scheduler thread**: check per-token Python work on `input_ids` at the entry, GC pauses in every process and implicit syncs while building a batch (cases 19, 21; `engine-design` §6).

**5.4 Test under the production CPU topology, not just fewer cores.** Apply the deployment's cpuset and CPU quota per process group, count threads per process (BLAS / OpenMP / tokenizer pools multiply by the rank count), keep background work running, and measure at the lowest, host-bound concurrency: spinning BLAS worker threads tripled one run's time (case 35).

## 6. Memory and numerics

**6.1 Measure peak memory after traffic over every request type** (including logprob and hidden-state requests): it was ~1.4 GiB above a fresh start. A cache flush that also empties the allocator makes the next large allocation call `cudaMalloc` again (case 22).

**6.2 A fused kernel replacing a framework cast changes overflow behavior**: PyTorch `.to(torch.float8_e4m3fn)` turns 512 into NaN, PTX `cvt.rn.satfinite` clamps to ±448; put |x| > 448, NaN and ±inf in FP8 precision benches (case 23).

## 7. Lossless validation (details in `reference/lossless-validation.md`)

**7.1 The whole-engine bar is "change vs baseline ≈ baseline vs baseline" in cross teacher forcing, not bitwise equality**: with TP MoE plus speculative decoding the baseline itself is not reproducible (`reference/lossless-validation.md` §1; case 24). The baseline scores the change's generations, greedy and with the recipe's sampling (top-1 hit rate, mean NLL of the actual token); the result must lie within the spread of ≥ 2 baseline runs with different batching, and if it does not, investigate. Teacher-forced KL is reported, never the verdict: a valid reordering moves it beyond the baseline-vs-baseline floor (7.3, 7.5).

**7.2 "Bitwise identical with the change on / off" cannot judge isolation**: changing only other requests' tokens left just 16–19 % of unrelated rows bitwise unchanged. Compare against that coupling; test tree masks by descendant perturbation (case 25).

**7.3 KL pitfalls** (cases 26, 27): teacher-forced KL runs only prefill / extend, never a decode or verify kernel; generation at 1 and 4 concurrent requests never reaches batch sizes 5–8, so a kernel that dispatches on batch size needs every batch size covered (7.4); any non-bitwise change redraws a reading, so pair per position instead of comparing means; with truncated top-K use a shared tail bucket (a lower bound) — "fill missing with the K-th value" is no bound and can go negative; self-check row alignment with offsets −1 / 0 / +1; for an outlying position check near ties, then Δlogprob per TP vocabulary shard.

**7.4 Check precision on decode and verify shapes.** Compare stock and the change on the same inputs using the [task's reference](../kernel-task-contract/reference/precision-contract.md#2-reference). Use the [three-way FP64 bench](reference/lossless-validation.md#6-three-way-fp64-bench) on tractable cases to investigate drift (case 29).

**7.5 Check MoE routing decisions directly.** Compare score errors and routing IDs, especially near the cutoff. KL alone can miss a routing change (§6.6 of the validation guide, case 26).

**7.6 Separate small differences in one process**: in-process A/B and shadow mode (compute old and new, compare, serve the old) remove batching noise; shadow mode caught an in-place buffer modification that unit tests missed (case 28).

**7.7 Speculative decoding and kernel tests**: audit offline the tree verify actually received; pre-fill kernel outputs with NaN and add canary rows (`reference/lossless-validation.md` §7, §8).

**7.8 Injection tests: run the positive control first.** A one-call-per-iteration loop was host-bound and could not trigger even a known-bad barrier; call back to back and detect in-kernel. In the engine the known-bad barrier left ~15 million stale sentinel lanes while every client finished normally. A PDL test's no-wait variant must actually read NaN (case 30).

**7.9 Take the union of static reviews, not a vote**, and test fast-path guards on CPU with a positive control (`reference/lossless-validation.md` §10; cases 13, 31).

**7.10 A fingerprint covers only what it saves** (`reference/lossless-validation.md` §5; case 13).
