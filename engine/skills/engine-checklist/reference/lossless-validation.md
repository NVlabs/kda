# Lossless validation: proving a performance change did not break the output

When to read this file: the change is kernel fusion, a new reduction order, scheduling, communication or speculative decoding, its author calls it "lossless", or you are writing or reviewing a validation harness.

SKILL.md §7 has the key points; this file has the methods. The measurements behind them are in `../cases.md` (cases 13, 23–31). Reusable tools live in `../tools/` (see `../tools/README.md`).

Contents: 0 Evidence tiers · 1 Whole-engine threshold and cross teacher forcing · 2 In-batch numeric coupling · 3 Pitfalls in KL measurement (3.1 prefill only, 3.2 single readings, 3.3 truncated top-K, 3.4 noise floor and outliers, 3.5 three passes in one launch) · 4 In-process A/B and shadow mode · 5 Whole-engine bitwise fingerprint · 6 Three-way FP64 bench (6.1 method, 6.2 verdict, 6.3 sink, 6.4 norms, 6.5 ±0 / argmax / overflow, 6.6 router) · 7 Speculative-decoding correctness · 8 Kernel unit tests · 9 Injection tests (9.1 collectives, 9.2 CPU protocol model, 9.3 PDL) · 10 Static review and guards

Baseline = the same engine version, unmodified, same flags. The change / the optimized build = the version under validation. Set thresholds from the baseline's own noise, not from "bitwise equal to the baseline": the baseline is not bitwise equal to itself, so it would fail that threshold too.

---

## 0. Evidence tiers

| Evidence | Resolution | Coverage | Blind spot |
|---|---|---|---|
| Whole-engine bitwise fingerprint (md5 of the KL result file for fixed inputs; verify count and correct-draft count at 1 concurrent request) | Bitwise | Only the saved inputs, positions and fields (teacher forcing runs prefill) | Real generation can differ while the fingerprint matches (§5); breaks when numerics depend on dynamic state |
| Kernel-level three-way comparison: baseline / the change / FP64 | Systematic bias, down to 1–2 % in error ratio | Selected shapes, including decode / verify | Misses issues when the reference skips a rounding point or the inputs contain no sink (§6.3) |
| In-process A/B, shadow mode | Same input, same batching; KL differences of order 4e-6 measured; bitwise | Real inputs inside the engine | Needs a measurement patch |
| Cross-engine teacher-forced KL | Noise floor ~1e-2 | **Prefill / extend only** (§3.1) | Not a single decode / verify kernel runs |
| Greedy output token agreement | Coarsest | Whole engine | The baseline's prefix agreement with itself is only 0.2–0.35 (§1) |

Tiers get coarser going down. A change meant to be bitwise uses tier 1. Any other change is judged by tier 2 per kernel and by cross teacher forcing (§1) for the whole engine; the rest help locate a difference.

## 1. Whole-engine threshold: the baseline is not run-to-run reproducible

- With tensor-parallel MoE plus speculative decoding the numerics depend on timing, so greedy picks at near-ties flip: the baseline does not reproduce its own outputs even at 1 concurrent request with the cache flushed, and agrees with itself on only 0.2–0.35 of the tokens as prefix agreement (case 24).
- So state the whole-engine threshold as "**the change vs baseline ≈ baseline vs baseline**". Run all three pairs with the same tool on the same requests: baseline vs baseline, the change vs itself, baseline vs the change.

**Cross teacher forcing** is more sensitive than prefix agreement. Take the tokens X generated, put them back through the baseline's prefill, read every position, and compute two numbers: whether the generated token is prefill's top-1, and the mean NLL.

- Verdict: the change → baseline must lie **within the spread of ≥ 2 baseline → baseline replicates**, each generated with a different batching (e.g. different concurrency), on both hit rate and NLL; if it does not, investigate. Do not use "hit rate no lower and NLL no higher than one baseline → baseline run": that compares two point estimates with no noise band, so an equivalent build fails it about half the time, and it is one-sided, so a shift in the "better" direction passes unexamined (case 24).
- Compute NLL from the actual token's own logprob (`input_token_logprobs`); a token missing from the top-K has no exact NLL.
- For a single large gap (6–10 nat), first check whether baseline → baseline has it at the **same request and same position**: in case 24 all of them did, after the end-of-turn marker, where the baseline's decode and prefill already disagree.

## 2. In-batch numeric coupling: bitwise equality with the change on / off cannot prove isolation

Within one forward, replacing only **other requests'** tokens moves the logits even of rows that have no mask relation to them: only 16–19 % of unrelated rows stayed bitwise identical (case 25). Inferred cause: MoE per-expert grouped GEMM, routing and ready-order reductions all change with batch composition. Consequences:
- In this kind of system, "bitwise identical with the change on vs off" is not an isolation criterion.
- Greedy speculative decoding on MoE does not guarantee the same output as non-speculative decoding either: the verify batch composition changes, so the numerics change.
- To decide whether one request's data leaks into another, compare paired against how much the other requests change (§7.1), not against 0.

## 3. Pitfalls in KL measurement itself

### 3.1 Teacher-forced KL runs prefill / extend only
- Teacher forcing concatenates the prompt and the reference output, runs one prefill and reads `input_top_logprobs`. The "decode segment" of the KL result is really **input logprob rows at output positions**, computed on the prefill / extend path. Decode / verify kernels (batch sizes 1–32, decode MoE, small-M GEMV, decode attention) never execute; a GEMV declared "not on the path" by the opposite reading was on the prefill path (case 26).
- This is about `kl_check.py score` only. `kl_check.py record` is real generation and runs decode / verify, but only at the batch sizes its concurrency reaches: runs at 1 and 4 concurrent requests never executed a decode kernel's batch-size 5–8 variants.
- Fill the gap with the kernel-level three-way comparison (§6) for decode / verify, plus the bitwise fingerprint at 1 concurrent request (§5).

### 3.2 A single KL reading moves with any non-bitwise change
- The reading depends on conditions (concurrency, cache state, cold start, logprob chunk size). Under fixed conditions it can be bitwise stable across launches, but any non-bitwise change redraws it, by ~±0.001 in case 26. In a bisection chain, the step where the reading jumps is not necessarily the step that lost precision, and a step where it did not jump is not cleared.
- Method: **position-wise pairing** (same reference, same set of sequences, ΔKL per position). Signs split evenly, the total concentrated in a few positions of one or two sequences, and a different sequence jumping when only the summation order changes: that suggests trajectory noise (a token switching experts at a near-tie) rather than a precision loss (case 26); confirm with the FP64 bench per shape and layer (§6). Systematic precision loss shows as many positions getting slightly worse together.
- A threshold can come from a "multi-perturbation noise floor": add a deterministic relative perturbation of the same size as the change (e.g. ±3e-6) to the router logits and see how far KL swings.

### 3.3 Accounting errors in truncated top-K KL
- Computing `Σ p·log(p/q)` over the top-K only, and filling tokens missing from B with B's smallest top-K value: neither side is a valid distribution, and the quantity **can be negative**; one such mean was relayed as "KL ≈ 0" (case 27). It is not a lower bound either: P = (0.60, 0.40), Q = (0.51, 0.49), K = 1 gives 0.0975 with filling, while the full KL is only 0.0163. Use it for relative comparisons only and never label it KL or a lower bound.
- Method: keep the **intersection** of the two top-K lists; put all remaining probability of each side into one OTHER bucket; compute the coarse KL on this common partition. Because both sides share the partition it is a lower bound of the full KL; TV gets both lower and upper bounds. A small lower bound does not mean the full KL is small.
- Never record a token missing from the other side's top-K as a sentinel such as −99: it produced a fake outlier of |Δlp| = 96.
- Alignment self-check: the first entry of a normal request may be empty (the first position has no preceding context), while scoring from a specified position has no such entry (SGLang example: `sglang.md`, row 7.3). Try offsets −1 / 0 / +1 and measure the hit rate of "row i's top-1 == recorded token i+off"; the offset with the highest hit rate is the right one. Tool: `../tools/kl_check.py align`.

### 3.4 Judging the noise floor and outliers
- Noise floor = baseline vs baseline, but with a **different batching**: the same inputs sent one at a time once and 8 concurrently once (or two different `--conc` values). Two runs with unchanged batching are often bitwise identical and give a useless floor of 0.
- Look at the distribution of each item's max KL, not only the mean. When reporting, state the estimator, K, the position set and the aggregation.
- When a single point exceeds the noise floor, first check whether it is a near-tie (the reference's top-2 gap), then compute the mean Δlogprob per TP vocabulary shard to rule out a bias in one shard.
- Tool: `../tools/diffbench.py` (fixed inputs, boundary lengths, several request types, with a noise-floor control).

### 3.5 Three passes in one launch separate two kinds of noise
In one launch: pass 1; pass 2 without a flush, reusing the radix / host cache left by pass 1; pass 3 after `/flush_cache`, prefill again with the same chunking. Pass 1 vs pass 2 = numeric difference from cache hits + run-to-run nondeterminism; pass 1 vs pass 3 = run-to-run nondeterminism alone. Do this for both the baseline and the optimized build.

## 4. In-process A/B and shadow mode

- Running the old and new paths in the same launch and the same batch compares the same input with the same batching, which removes the noise that batching adds: a KL difference of 4.2e-6 showed against a cross-engine floor of ~1e-2 (case 28).
- **Shadow mode**: in the engine, compute both the old and the new path on every call, compare them (element by element for a change meant to be bitwise), and keep serving the old path's output. It catches what unit tests with fresh inputs miss, such as an in-place write to a buffer the new code assumed was written once (case 28).

## 5. Whole-engine bitwise fingerprint

- An unchanged md5 of a teacher-forced KL result file (1 concurrent request, fixed inputs) shows only that **the saved positions and fields** are bitwise equal: it stayed the same while generation near the context limit matched the baseline on 5 of 7 tokens (case 13). It breaks when numerics depend on dynamic state, such as a placement-dependent reduction order or a node-local autotune cache.
- Before concluding "bitwise is impossible", try copying the reduction structure of the path being replaced: a GEMV that reproduced the library's split-K count at every M kept the whole-engine md5 and most of the speedup (case 26).

## 6. Three-way FP64 bench

### 6.1 Method

Use this diagnostic on shapes where an FP64 calculation fits. For large
workloads, follow the [task's reference policy](../../kernel-task-contract/reference/precision-contract.md#2-reference)
and use smaller cases to isolate the source of drift.

Run the same inputs through stock, the changed path and the FP64 reference.
Use the actual engine dispatch on both paths. Preserve required rounding
points such as FP8 KV storage and the recipe's NVFP4 dequantization.
Keep the reference output before its final cast to measure rounding error.

Metrics, pooled over elements (tool `../tools/precbench_metrics.py`): `relL2` = ‖out − ref‖₂ / ‖ref‖₂; `max_rowrms` = max |out − ref| / RMS(ref) of that row; `off_nearest` = share of elements not equal to the nearest bf16 value of ref; `gt1ulp` = share of elements with error above 1 bf16 ulp.

Cover decode, verify, mixed batches and prefill at relevant dispatch
boundaries. For nondeterministic paths, repeat the same input and report
the distribution.

Inputs: a synthetic attention sink and deep-layer real activations (6.3), norm branches that nearly cancel the residual (6.4), rows with ties, NaN, ±inf and ±0, and FP8 overflow (6.5).

### 6.2 Verdict
- Apply the task's per-output bounds to the reference it specifies. Treat the FP64 error ratios and `precbench_metrics.py` flags as diagnostics.
- Calling a failure "lower precision" needs a systematically larger error and a cause: a narrower dtype, an approximate formula, or more values landing in a narrower representation. Same dtype, only the order changed and error of the same magnitude is a reordering.

### 6.3 Keep every rounding point in the reference and put a sink in the inputs
A reference that skipped one of the baseline's rounding points read an FP8 attention regression as +0.44 % instead of +6.3 %, and only inputs with a synthetic sink (position 0 about 10 logits above the rest) exposed it (case 29). Keep every rounding point, add a synthetic sink to attention inputs, then confirm severity with deep-layer real activations dumped from the engine.

### 6.4 Norm tests need inputs where the branch cancels the residual
Include rows where branch and residual point opposite ways and cancel to 1/10 and 1/100, and compute the reference statistic from the baseline's rounding point (the bf16 value written back to the residual stream): a one-pass fused norm that looked fine on random inputs was off the nearest bf16 on ~10 % of such rows (case 29).

### 6.5 ±0, argmax and overflow semantics
- ±0 is also a bitwise difference. An implementation where "the owner writes whole rows directly to each GPU" can produce −0, while the baseline's all-reduce sum never does. Normalize −0 to +0 on the read side.
- Match the baseline's argmax semantics case by case: ties pick the smaller id; NaN is never picked (a fused lm_head that picked the first NaN went unnoticed until shadow mode, case 28); ±inf and saturated values; cross-GPU reduction picks the lowest id. Put many rows with ties, −inf, and mixed-in inf / NaN into the test inputs.
- Overflow: include |x| > 448 in FP8 inputs (SKILL.md 6.2).
- Normal non-bitwise sources to expect: NCCL ring reduce-scatter rounds to bf16 at every hop; a fused kernel drops intermediate rounding points; in-batch completion order shuffles result files, so sort by key before diffing.

### 6.6 The router is a discrete amplifier
A router change that stayed fp32 but lengthened accumulation chains (error ~2× the previous path, no routing differences on synthetic data) moved teacher-forced KL at the output positions by +9 %, and a version with smaller error than before had the worst KL: **KL is not monotonic in router precision** (case 26). Judge router changes by FP64 error and routing-id agreement, with position-wise paired KL (§3.2) to locate differences, not by a single mean KL.

## 7. Speculative-decoding correctness

### 7.1 Descendant perturbation test (tree mask leaks)
- Every few tree-verify steps, take one step and run the verify forward three times: a control (the same input again); a perturbed one, where in some request rows (e.g. the even ones) a random node v gets its **strict descendants** replaced with random tokens, the other request rows left untouched as the same-forward "other requests" control; and the real forward.
- Compare the logits change "perturbed vs real" over five node classes: other requests / v itself / ancestors of v / other non-descendants / descendants.
- Verdict: the change of v, of ancestors and of other non-descendants, minus the change of unperturbed requests in the same forward, paired, must be ≈ 0. Forwards with no unperturbed request are not paired. Descendants must change, which shows the perturbation took effect. State the conclusion as "no leak detected on these samples" (numbers in case 25).
- To prove the harness can detect a bad mask, also run a variant that deliberately opens one wrong attention edge (a known-bad implementation); it must be judged a leak.
- Do not judge by "any bit changed = leak": in-batch coupling (§2) makes every class change.
- Analysis tool: `../tools/masktest_cls.py` (you write the measurement patch yourself; record format in `../tools/README.md`).

### 7.2 Offline audit of tree invariants
Record the buffers verify **actually received** (not the tree builder's return value) and check every step and row:
- `parent[0] = −1`, `depth[0] = 0`, `anc[0] = 1`;
- for j ≥ 1: `0 ≤ parent[j] < j`, `depth[j] = depth[parent[j]] + 1`, `anc[j] = anc[parent[j]] | (1 << j)` (no node can see a non-ancestor);
- committed tokens and length == the greedy walk on this tree over the target's per-node argmax (pred).

Tool: `../tools/tree_audit.py`.

### 7.3 Greedy-only fast paths
Fast paths such as tree verify and verify inside mixed steps are valid only for all-greedy batches, usually through a batch-level switch. Test invariants, not bitwise equality:
- With 8 greedy requests running, insert one at a time: temperature 0.8, frequency_penalty, min_new_tokens, logit_bias −100, json_schema, return_hidden_states. Pass: banned tokens never appear, JSON parses, length is exact, stop happens where it should.
- At the same bs, alternate "all-greedy steps" with "steps that mix in one temperature 0.7 or logprob request", and compare the greedy rows' logprobs.
- Send the same prompt once with and once without logprobs, `max_tokens=1`; the first token must match (this covers prefill paths that switch on logprobs, such as "compute only rows that need logits"). Lengths: 1 / 9 / 257 / 2049 / 4097 / 16385 / 32769 / 65K / near the context limit. First fix the cache condition (flush, or all hits) and run it on the baseline against itself: on the baseline too, the greedy first token of a cold prefill and of a cache hit can flip at near-ties.
- A single-token check cannot prove multi-step tree accept. For the tree path, also generate multiple tokens and check hit counts and committed results (the near-limit bug was told apart as 5/7 vs 7/7 only with multi-token generation).
- `../tools/diffbench.py`'s SA2 group (`--groups SA2`, greedy invariants) implements the first item above.

## 8. Kernel unit tests: sentinels and canaries

- Pre-fill output and receive buffers with NaN (or an impossible value), not 0. Only then do missed rows show; with 0, "rows that should be 0" and "rows never written" look the same.
- For rows that are semantically 0, such as "rows with no local routing", assert **exactly 0** (with the output pre-filled with NaN).
- Tail overrun: allocate the underlying buffer with M + 64 rows (or M + the largest tile height), hand the kernel a view of the first M rows `b[:M]`, and after the run check that the 64 canary rows are untouched.
- Graph tests: capture may execute nothing, so re-fill the sentinels before replay; change inputs between replays so the previous replay's correct result left in the buffer cannot pass as this one's.
- Some contract violations give correct results in every plain run (a shared-to-remote-shared bulk copy aimed at its own CTA; the destination must be another CTA). Those are review items (`kernel-to-engine`, step 1), not tests.
- Tool: `../tools/kernel_canary.py`.

**Shape sweep recipe** (for kernels that dispatch on M, such as norm / GEMV / MoE): every M from 1 to 600; 2^k ± 2 up to 32,768; ±1 around every configuration boundary (dispatch table, tile, a parallel-path threshold, chunk cap); values ≡ 1 mod 8 (worst tail block); special rows (all zero, tiny, overflowing, Inf, NaN); graph replay; a 3,000-step soak alternating eager and graph.

The engine-level boundary-length table is `bounds()` in `../tools/diffbench.py`: every power of two and the chunk and window sizes ±1, plus the region near the context limit.

## 9. Cross-rank and concurrency: injection tests

### 9.1 Custom collectives
- Injection: inside the kernel, one rank first writes a NaN sentinel to the target rank, spins for some cycles (20–200 µs), then writes the real value, then sends the arrival signal. After the barrier, the victim scans that block **inside the kernel** and counts sentinels.
- Use small integers as inputs (exact in bf16 under any summation order) and check every element of every call on the GPU. Classify wrong elements as "this rank's unreduced input / the previous call's result / other" and attribute them to the shard owner.
- Positive control: the old, known-bad barrier must make the victim wrong. In the engine its errors were completely silent: ~15 million sentinel lanes while every client finished normally (case 30).
- Traps (case 30): issue several calls back to back, since a one-call-per-iteration loop is host bound and the fast rank never reaches the next call; detect in-kernel, since the late store fixes an in-place buffer before a host-side check runs; use per-source sequence numbers, since a SUM counter lets the fast rank's next arrival stand in for the slow rank's current one.
- Tool: `../tools/collective_inj_test.py` (the harness part; in-kernel injection requires editing the kernel source, see the README).

### 9.2 CPU model of the protocol
When two barriers share one counter word, parse the protocol parameters from source (which word, whether the increment is multiplied by world size, whether the signal goes through a flag or a per-source slot) and simulate 8 ranks on CPU under random interleavings. On one regression every random schedule deadlocked; on real hardware it showed as occasional hangs or early release.

### 9.3 PDL races
- Positive control: build a variant of the same consumer with `griddepcontrol.wait` removed; the producer writes NaN first, triggers `launch_dependents`, waits a while, then writes the real values. Report the fraction of runs in which the no-wait variant reads NaN. CUDA only guarantees the dependent kernel *may* start early, so the hit rate depends on the rig; zero hits means the harness never created an early-consumption window, and "0 errors" in the real test does not count.
- Cross-rank skew: SIGSTOP / SIGCONT one rank's scheduler process (1–100 ms in turn), or pin one rank to a single core.
- Tool: `../tools/pdl_race_control.cu`.

## 10. Static review and guards

### 10.1 Take the union of several independent reviews
Take the union of reviews; do not vote: a real silent bug was raised by only 1 of 20 independent reports, and an audit ruled it "unreachable" without checking the real admission limit (case 13). Check every "unreachable" conclusion against the clamp boundary using the real admission limit (input length + output length + draft count).

### 10.2 Per-site question list
Answer for every change site:
1. **Numeric path**: which kernel the baseline runs and which the optimized build runs; dtypes of inputs, weights, accumulators and outputs; where rounding to bf16 / fp8 happens and whether overflow saturates; reduction order (split-K, split-KV, cross-GPU reduction); any approximation the baseline does not use (fast exp / rsqrt, polynomials, lookup tables); whether eps and scale match the baseline.
2. **Less work**: anything the baseline computes that the optimized build skips: padding rows, keys outside the window, early exit, experts, norms, layers, drafts.
3. **Special cases**: are new thresholds and constants still **correct** for another model / workload / batch size (merely slower is fine)?
4. **Guards**: are the fast path's entry conditions complete (see 10.3), and does it fall back to the baseline path when they fail?
5. **Shapes that actually occur in the engine**: list them and hand them to the three-way bench.
6. **Memory**: new persistent allocations, their size and conditions.
7. **Host mirrors**: any host-side variable that caches the state of a device buffer that a CUDA graph replay also writes (SKILL.md 2.4, case 12).

### 10.3 CPU tests for fast-path guards
- Method: use AST to extract the original function from the tree under test (with the module-level functions and constants it references) and execute it in a stand-in module; the engine's and kernel libraries' imports go to stand-ins, and kernel launches are replaced by stand-ins that record calls. No GPU needed.
- **Positive control**: run the default configuration first; the fast path must be taken (the kernel is called or the predicate returns True), otherwise report ERROR. Without this step, incomplete stand-ins make everything fall back to the baseline path, which reads as "guard fixed".
- Guard dimensions that let wrong cases through (case 31): memory-pool layout, model dtype, constants such as eps, attention backend and its precision, verify mask kind, parallel modes with early returns, SM count, platform, inference-mode tensors, and per-rank decisions from local data.
- Limit: stand-ins are written against the current code. If a fix moves the logic to another module, the check may still read "PRESENT". The positive control only guards against a false "fixed", not against this miss.
- Tool: `../tools/guardlib.py`.
