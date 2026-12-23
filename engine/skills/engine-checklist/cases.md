# Cases

When to read this file: a check in SKILL.md needs its real trigger conditions, numbers and fix; look it up by case number.

Setting: SGLang v0.5.23 on one 8×H200 node, a MoE with about 800B parameters served with tensor parallel 8 and expert parallel 8. Expert weights are NVFP4; Hopper has no FP4 tensor cores, so they run as W4A16. Attention mixes sliding-window (SWA) and global layers; block speculative decoding (DFlash, extended with tree verify and with verify rows inside mixed steps), HiCache and CUDA graphs are on. The workload is multi-turn long-context chat with first turns of about 80K tokens. "Baseline" is unmodified SGLang v0.5.23 with the same flags; "the optimized build" is the engine under test.
Engine-level numbers come from this node; kernel precision benches ran on one or four GPUs, and protocol models are CPU simulations; each case says which. Re-measure for another model or GPU. Findings that come from code reading or inference rather than a measurement say so in words.

## Contents
1–5 inference-time JIT and warmup · 6–12 whether a test ran the changed code · 13–16 edge shapes (and 32, the final broad battery) · 17–18 cross-rank hangs and divergence · 19–21 host side · 22–23 memory and numerics · 24–31 lossless validation · 33–36 kernels in the engine (few free SMs, neighbors, host CPU, silent fallbacks)

---

## 1. Inference-time compilation: the item that kept being underestimated
- Symptom: at 4 concurrent requests the first pass over the benchmark was 2–2.6 s slower than the second. nsys caught one 180 ms stall of all 8 GPUs at once, caused by a Triton runtime (JIT) compile.
- It was raised several times and deprioritized each time; one estimate put the first-pass stalls at only 0.3–0.6 % of wall clock per concurrency level. Why the estimate was wrong:
  1. measurements recorded only the second pass at each concurrency level, and statistics took the median over runs;
  2. the only metric was "JIT cache files written to disk" (cuBLASLt lazy loading writes nothing);
  3. fixing one local piece (warming up some of the shapes) was taken as solved.
- After making "zero compiles and zero lazy loads during inference" an invariant, 11 sites were fixed, all bitwise unchanged: inference-time Triton compiles 13–18 → 0, slow cuBLASLt calls → 0 (process in case 2). The gap between the cold first pass and a warm pass shrank to within single-launch noise (about ±0.3–0.5 s; this method cannot resolve smaller differences).
- Host stalls overlap with GPU work: report "first launch of a new kernel", "host wait", "all GPUs idle" and "request wall clock" separately; do not count each GPU's host stall as wall-clock loss.

## 2. cuBLASLt lazy loading
- Symptom: a `torch.mm` in the mixed step whose row count varies per batch. Each new row count blocked the host in a CUDA launch: `cuKernelSetAttribute` slow calls (> 5 ms) totaled 644 across 8 GPUs, 14.2 s cumulative per GPU. With nsys attached a single call took 632–713 ms; without nsys a CUPTI probe recorded per-concurrency-level maxima of 447–693 ms, and the first long request at 1 concurrent request took about +0.4–0.7 s.
- Cause: cuBLASLt loads a kernel only the first time it is used, and setting its attribute waits for the GPU to drain. Eager mode does not avoid it.
- Fix: sweep every M that will occur at startup. Three versions:
  1. the first swept with a stride and covered 100 / 103 first loads; startup about +17 s (single-GPU estimate);
  2. an intermediate version still had 16 slow calls: 0.16 / 0.69 / 0.69 s per GPU over three cold starts;
  3. a full per-row sweep, plus the router and lm_head GEMM groups: 0 slow calls; whole-engine startup +84–113 s (different hosts, average about 97 s); peak unchanged.
- Warming up only some M values is not enough; the remaining M values still stall. Sweep order → case 3 (small to large raises the startup peak).

## 3. Lazy loading and specialization during inference (beyond cases 1 and 2)
- Triton `JITFunction.warmup()` compiles but does not load. The first real launch's `cuModuleLoadData` waits for the GPU to drain: 648 ms measured. Fix: in init, do one real launch with empty arguments (e.g. `num_pages=0`).
- Pointer-alignment specialization needs `do_not_specialize_on_alignment`; `do_not_specialize` only covers value specialization (== 1, % 16). In Triton 3.8, `do_not_specialize` on tuple arguments has no effect; split them into scalar arguments. Constexprs such as `next_pow2(bs)` must be pinned on the host. With `top_logprobs_num` as a constexpr, each new value compiles on first occurrence; single kernels took 0.05–0.6 s each (0.6 s was the largest).
- An eager NCCL all-to-all on the TP group creates its P2P resources only on first use: about a 7 s stall in the engine, plus extra GPU memory; it was replaced by an all-gather.
- The cuBLAS M warmup sweep going small to large made the caching allocator grow repeatedly, startup peak 142,874 MiB; sweeping large to small returned to the no-sweep level.
- A warmup request added to cover the logprob path had about 2,500 rows of input logprobs, chunked by 2,048 rows; each chunk's full-vocabulary fp32 logits are about 1.6 GB, raising the startup peak by 3.2 GB; two short requests of 512 / 513 tokens returned it to the original level.

## 4. The "cold-start test" was not cold
- A local cold-start acceptance reported "zero compiles", but was contaminated in three places:
  - the benchmark client's entry check ignores `--warmup 0` and sends requests anyway;
  - the job script sends 2 warmup requests by default;
  - the client re-probes each time it restarts for a concurrency level.
- All the compiles happened in these requests, so the timed window looked clean.
- Clearing caches does not simulate a true cold start: clearing only the Triton / Inductor caches gave cold vs warm −0.26 % (standard error 0.25 %), a fresh container −0.10 %; both look like "no cold-start cost". Items that never touch disk, such as cuBLASLt lazy loading, are unaffected by caches and must be counted with a driver-level probe.
- Example of an allowed exception to list explicitly: HiCache loads its transfer module on the first swap-out, 5–33 ms.

## 5. Bugs in the warmup code itself
- SGLang v0.5.23: `voice_chat` and `prefill_shapes` in `entrypoints/warmup.py` generate token ids with `np.random.randint(2**16)`; for a model whose vocabulary is smaller than 65,536, enabling these warmups goes out of range.
- A concurrent-prefill warmup added in the optimized build (not in SGLang) always sent 40,001 tokens regardless of the context limit: with `--context-length` ≤ 40,008, the tokenizer manager raises ValueError and the engine fails to start. Fix: truncate to the limit; skip it if it does not fit.
- If warmup takes a pruned path such as "compute only the rows that need logits", the graph pool is sized too small. Warmup must take the widest path.
- A misjudgment: a warmup added for the draft model was judged "hung at startup" and reverted. In fact the disk was full and the scheduler process's log was not written, so the job never saw the ready log line; `/health` and `/v1/completions` answered directly, and the patch passed acceptance afterwards. Before declaring a hang, query the engine directly.

## 6. A bitwise check never ran the code under test
- The optimized build added tree verify and verify rows inside mixed steps on top of SGLang's chain-only DFlash; both were switched off for any batch containing a logprob request. The bitwise check at 1 concurrent request used teacher-forced scoring, which requests logprobs, so no tree was built and no verify row ran inside a mixed step: tree-path coverage was 0, while the change under test was exactly the tree-building logic.
- Remedy: greedy generation without logprobs, per-token comparison, and hit counts recorded for tree / mixed / chain, so the check proves it ran the path it claims to test.

## 7. Acceptance scripts passed bad samples
- Given 6 kinds of bad JSON (`passed=false`, `correctness={}`, an empty list of levels, output too short, etc.), the result-check script exited 0 on all of them and printed ALL MATCH.
- The log-analysis script printed "ok 0 events" when there were no probe logs at all.
- The compile probe's return value was hard-coded to 0, and it did not record `cuMemFree`.
- Fix: wrap an integrity check around it (all concurrency levels present, every rank's probe initialized, complete time window), then use the bad samples and "one rank's log deleted" as negative controls; the expected result is INVALID.

## 8. CUDA graph dedup path and the driver
- SGLang v0.5.23's `cuda_graph_dedup_mixin.py` runs only with `SGLANG_ENABLE_CUDA_GRAPH_DEDUP=1` (default off in `environ.py`; on in the measured deployment). It merges graphs with the same signature into one executable and calls `cudaGraphExecUpdate` when switching buckets, asserting on failure; the signature does not include PDL attributes. When the driver cannot read `preferredClusterDim`, nodes with a nonzero cluster dimension are treated as opaque and their graphs are kept separate; ordinary kernels still dedup.
- On the local driver (580) the attribute could not be read and almost every graph contained cluster kernels: 9,759 graphs → 9,605 executables, almost no merging. On a node with driver 595.91 the same flags merged 6,792 prefill graphs into about 445 executables; the prefill graph pool shrank from 9.06 GB to 6.68 GB and post-capture KV sizing turned the savings into KV (3.19M → 3.52M tokens). Forcing dedup locally reproduced this (6.73 GB). So a driver change both moves memory numbers and runs the merge path for the first time on every kernel newly placed in a graph.
- Validation done: forced merging in a test build, 9,759 → 566 executables; cold start at every concurrency level, three more runs at 32 concurrent requests and a run with logprob requests: 0 asserts, 0 tracebacks, the 1-concurrent KL fingerprint unchanged, wall clock unchanged at every level. Cost: about 126,000 `cudaGraphExecUpdate` calls per GPU during inference (about 2.2 s host time per pass in total, hidden under GPU time).

## 9. Fast-path enable key differs from the graph capture key
- Found by code reading, not reproduced: the worker decides whether to enable the tree from the **raw bs**; the decode graph decides whether to attach tree buffers from the **padded size**. Whenever raw bs ≤ 32 but pads to a capture size with no tree buffers (`--cuda-graph-bs` lacks 32, or DP-attention padding), tree-shaped tokens are verified with chain attention: silently wrong. The measured deployment captured every bs separately, so it could not be reached there. Fix: cap tree batches at the largest captured size not exceeding the original cap, and disable the tree under DP attention (→ `engine-design` reference/spec-decode.md).
- Same class, also found by code reading: with context parallelism on, the attention adapter returns early and skips the tree check.
- When graph coverage changes, the parallel mode changes with it: mixed steps that fell back to eager took plain tensor parallelism instead of a custom sequence-parallel prefill path (each GPU takes a slice of the prompt's tokens); with that path off, pure prefill measured 44 % slower; about 40 % for mixed steps is extrapolated, not measured (→ `engine-design` §4).

## 10. Per-request side state not written
- The draft source's per-request token table was written only on extend and tree accept; chain accept, plain mixed extend, falling back to eager chain when a tree was intended but the draft graph did not run, and HiCache load-back all skipped it. Skipped positions hold 0, and 0 equals 0, inflating the match length. The holes were real bugs and were fixed.
- A −3.5 % acceptance length at 32 concurrent requests seen at the same time (an offline replay showed +8.4 % with a different draft scoring) was once blamed on these holes. Two replays, 54,254 steps at 4 and 16 concurrent requests and 45,624 steps at 32: 0 hits on these paths under the benchmark configuration; the drop came from the draft scoring method, and acceptance at 32 concurrent turned positive after changing the scoring.
- Lesson: audit side state on requests that actually took the fallback paths; compare performance under the same scoring method instead of explaining a difference with "there was a hole".

## 11. Tree accept edits `req_to_token` and collides with request-slot reuse
- Under overlap scheduling a finished request still runs one more verify step, and its request slot has already gone to a new request; tree accept editing `req_to_token` wrote another request's KV into the new request's prompt positions. First-turn agreement with the baseline at 16 concurrent requests: chain 0.565, tree 0.126; 7 of 16 first turns differed at the very first token. Fix: accept does not touch the page table; it moves K / V rows instead (→ `engine-design` §3).

## 12. A host-side high-water mark went stale after a CUDA graph replay
- SGLang v0.5.23's FA3 backend zeroes the padding tail of its SWA write-location buffer on every decode step (`self.cuda_graph_swa_out_cache_loc[n:].zero_()` in `layers/attention/flashattention_backend.py`). The optimized build replaced the memset with a Python high-water mark and cleared only up to it.
- SGLang's metadata CUDA graph (`SGLANG_ENABLE_METADATA_GLUE_GRAPH`, default off) also writes `[:n]` of that buffer on replay, but a replay does not run the Python code that updates the mark. Sequence: capture the bs-32 and bs-1 metadata graphs, replay bs 32, then an eager batch of 3 requests padded to 4: slot 3 kept the stale value 103 where the baseline writes 0, so the padding row's KV would be written into a live request's (or a cached prefix's) SWA slot.
- Found by code review and confirmed as buffer state with a CPU state-machine replay; corruption of a live request was not reproduced on a GPU. The served configuration could not reach it (metadata graph forced off, padding disabled); an SWA model with the env on and padding allowed could.
- Fix: restore the per-step memset (cost: one memset per eager step, µs scale). Lesson: a host variable that summarizes a device buffer must be updated by every writer, including graph replays, or not cached at all.

## 13. Silent verify truncation near the context limit (custom attention backend; SGLang's FA3 unaffected)
- Context limit L = 131,072. Admission allows input ≤ 131,065 (L−7) and input + output ≤ 131,070, so during generation the prefix can reach 131,069. Verify uses `cache_seqlens = prefix + 8`.
- The custom backend's verify-graph page table has width L, and the history length was clamped to `max_pages − 8` = 131,064. Verify steps with prefix > 131,064 drop the newest 1–5 history tokens, and the RoPE positions of the new rows in SWA layers go wrong with them (single GPU vs FP64: SWA-layer max error 2.3–3.7, normally 0.02–0.04). SGLang's FA3 backend reads only history columns < L and is unaffected (found by code reading).
- Whole engine: input 131,063, output up to 131,070: before the fix both tree and chain matched the baseline on only 5 of 7 tokens; after the fix 7 of 7. The md5 fingerprint of the fixed-input teacher-forced KL file at 1 concurrent request was identical before and after the fix: the fingerprint cannot see this bug.
- Fix: clamp to the page-table width itself, `min(seqlens − 8, max_pages)`; admission guarantees prefix < L, so reads stay in bounds. After the fix, narrow table vs wide table: 20/20 bitwise identical; for prefix ≤ 131,064, bitwise identical to the pre-fix build.
- How to verify: inputs 131,063 / 131,064 / 131,065 (L−9 … L−7, i.e. from L − draft count − 1 up to the largest admitted input) with outputs 7 / 6 / 5, `ignore_eos`, batch 1 and 2, once with graphs and once eager, without logprobs, per-logit against the baseline to find the first difference.
- How static review missed it: only 1 of 20 independent review reports raised this site. The formal audit saw the clamp and judged it "unreachable" because "it only changes anything past the page-table width", without checking the real admission limit. Earlier whole-engine tests used logprobs and took chain, so they did not cover it either.
- How range tests missed it: the longest conversation in the test corpus was ~87K tokens. The one 120K-token first-turn test errored in the client, was logged "untested", and the next plan tested 100K instead. Kernel-level suites had certified the attention kernel for any page-table width; the clamp was in the wrapper. A test that cannot run at a boundary is a finding about that boundary.

## 14. Short chunks when the KV pool is full (suspected, then refuted)
- Under the local workload, peak pool occupancy was only 0.71–0.72 and retract never happened.
- Suspicion: when the pool is full, `available_chunk_tokens` (`mem_cache/prefill_budget.py`) has no lower bound, so it may cut an intermediate chunk shorter than the SWA window and compute it wrong. An earlier version with the per-rank cut guard of case 18 had failed teacher-forced KL on 14 of 24 sequences while producing chunks shorter than the window (case 18). Retest on a later version with `--chunked-prefill-size 1024` (every intermediate chunk shorter than the window), 24 teacher-forced sequences: 0/24 with KL > 0.2, all means within the baseline-vs-baseline noise floor. No fix was needed for short chunks; the earlier 14 / 24 failure remains unexplained.
- How to exercise the full-pool path: shrink the pool with `--max-total-tokens` and lengthen outputs so the pool fills mid-decode. Measured: 80 retract log lines, 32/32 and 8/8 requests completed, 0 tracebacks. The tracked requests' KL against the same requests run alone on the same build was within normal batch drift; the baseline control is in case 32 (16 retract lines, KL 0.003–0.006).

## 15. TTFT ratio worsens with short outputs (check: `engine-design` 4.6)
- The prefill delayer with 32K chunks pushes small prefills back. On a less-tuned version with 50 output tokens per turn, follow-up-turn TTFT p90 was 1.34–1.61× the baseline at 16 concurrent requests and 1.43× at 32; a retest on a later version gave 3.96× at 16 and 1.67× at 32.
- Cause: short outputs mean fast request turnaround and denser prefills, so more follow-up turns queue behind other conversations' large chunks; and the baseline's TTFT is already small when each turn adds little. Grouped by "queued behind a large chunk or not", every group was faster than the baseline (→ `engine-design` §4).
- How to verify: run the baseline and the optimized build on the same host, 50 output tokens, 64–200 new tokens per turn, and read follow-up-turn TTFT p50 and p90 at every concurrency level.

## 16. Out-of-vocabulary `input_ids`
- When `/generate` is called directly with `input_ids`, the tokenizer manager validates only `token_ids_logprob`, not `input_ids`.
- SGLang's embedding with TP > 1 masks out-of-range ids to zero rows (errors when async assertions are enabled); at TP 1 it gathers directly. A custom sequence-parallel embedding in the optimized build skipped the row on all 8 GPUs when `id ≥ vocab upper bound`, so it read whatever the communication buffer held from the previous use; output is nondeterministic (no crash, other requests unaffected).

## 17. Multi-GPU hangs
- Measured signature: 7 ranks waiting at the first barrier of a pull-style all-reduce, the 8th stuck in a local kernel that cannot be halted.
- Bisection (several fresh launches per config, 3 full workload rounds per launch, counting the fraction of launches that hang): with expert replicas and PDL on the replica path both on, about 60 % of launches hung; replicas fully off: 4/4 clean; only the replica PDL off: 3/3 clean. "Replicas fully off" is the control group, not the post-fix result.
- Candidate root cause: an entry in the replica plan table points back to the home rank, and the plan loop spins. The patch explains the signature, but the scene on that rank was never captured, so the mechanism is not directly confirmed; the patched build was clean over 2 full launches + 1 partial launch.
- Same-class risks found by the same round of static reviews (code reading only; no hang observed):
  - multimem lazy setup chooses its communication route from the local rank's `data_ptr % 16`, so ranks may choose differently (engine inputs come from aligned fresh allocations, so it never triggered);
  - one delayer decision looks only at local state;
  - a persistent kernel requires all CTAs co-resident and deadlocks under deployments that limit SMs, such as MPS.
- Another class: when the custom sequence-parallel path's init throws, only the failing rank falls back to None; the other ranks wait until timeout.

## 18. Decisions and plans computed per rank
- Incident: a first-token-latency guard in the optimized build (budget 48 ms, cut-point floor 2,048 tokens) measured per-token cost with each rank's own `time.perf_counter()` and set the prefill chunk cut point = budget / cost. When the cost was below about 23.4 µs per token the cut point exceeded the floor; each rank built its batch independently and could compute a different value. Measured in a debug build: ranks 0–3 cut at 2,367 tokens and ranks 4–7 at 2,368 (20.271 vs 20.267 µs per token), so ranks forwarded different token counts in the same forward. Fix: all-reduce (MAX) every cost sample on the attention-TP CPU group first.
- Linked by inference, not proven: rare hangs at prefill graph launch with the guard on, and an earlier failure of a build with this guard (cuts not yet floored at the window, so some were 1,968 tokens): teacher-forced KL ≈ 1 on 14 of 24 sequences (top-1 about 0.7) while text match rate stayed in the normal range. That failure was attributed at different times to chunks shorter than the sliding window and to per-rank cut points; neither was confirmed, and its root cause was never found (short chunks gave normal KL on a later version, case 14). What it does show: text match rate cannot see this class of error, teacher-forced KL can.
- Why the divergence was missed: on a single GPU there is only one rank, and while per-token cost was above ~23.4 µs the cut clamped to the 2,048-token floor, so all ranks agreed.
- A custom sequence-parallel exchange reused the "send-time word" as the arrival flag; send times differ per GPU, so a per-batch expert-borrowing plan (which ranks compute part of the most loaded experts' rows) computed redundantly on each GPU differed, and the bitwise comparison at 1 concurrent request failed. A plan may only consume inputs that are identical on all GPUs.
- After an expert-replica plan failed to install on some layers, the chooser was disabled globally, but stale plans left on other layers were still used for decode; later expert re-placement updated only the mapping, not the plan, which may compute the wrong expert (reproduced on CPU with AST extraction and symbolic weights; conditional).
- A new barrier shared a counter word with the old multicast barrier, which still assumed flag == counter. CPU protocol model: 100 random schedules, 100 deadlocks, 40 of them with an early release first; real 4-GPU and 8-GPU runs both hung.
- Tree accept is not broadcast from rank 0: if a custom logit processor gives different results per rank, ranks commit different lengths: hang or wrong KV writes (found by code reading).

## 19. Per-iteration cross-rank CPU communication
- The scheduler does 3 gloo collectives per scheduling iteration: request-receive broadcast, HiCache readiness count, prefill delayer negotiation; SGLang v0.5.23's delayer negotiates once even in pure-decode iterations with an empty queue.
- With `--enable-prefill-delayer`, on a host with slower single-thread performance (estimated 1.6–2.2× slower, not measured directly), 1 concurrent request took about 13.3 ms per step; a later build on which idle iterations skip the negotiation took about 9.0 ms. The two numbers come from different builds; attributing the drop to the skipped negotiation rests on cross-checks such as the injection below, not a same-build A/B. Removing only one of the communications does not help: the wait moves to the next sync point. Emulating "12 cores per rank" on the fast host did not reproduce it; use delay injection instead (+3 ms per call: slowdown at 1 concurrent request 10.5 % before skipping the negotiation, 1.4 % after). Mechanism → `engine-design` §4.
- Same class: per-token validation of `input_ids` at the HTTP entry cost 14–18 ms per request, stalling 110–250 ms at the start of each pass at 16 and 32 concurrent requests.

## 20. Pinned host memory
- The HiCache host pool is prefaulted and pinned at startup. The draft model's host pool was sized by the full token count (81.3 GB per rank), outside the `--hicache-size` budget, pinning about 380 GiB more than the baseline.
- When total pinned memory nears the cgroup limit, the last `cudaHostRegister` must reclaim page cache first. Over 382 local launches, the "draft pool allocation starts → engine ready" window exceeded 90 s in 38 (10 %), max 662 s; with a baseline-sized pool the max was 22 s.
- Host pools are freed only on clean exit. After SIGKILL the kernel takes tens of seconds to unpin; starting the baseline right away on the same machine would stack past available memory (estimated from the two engines' pinned amounts, not measured). SIGTERM measured 26–33 s to exit fully, leaving ample headroom for the next launch.

## 21. GIL, locks, GC and implicit syncs at the entry
- When a batch of long first-turn prompts arrives at once, rendering and encoding in the default executor fight the event loop for the GIL: the first request at 32 concurrent takes 0.6–0.9 s to reach the scheduler, with the GPU fully idle meanwhile; in a standalone microbenchmark, 32 concurrent encodes are not slow. Locking every encode adds about 450 ms TTFT to follow-up turns right behind first turns, so only long cache-miss encodes may take the lock (→ `engine-design` §6).
- GC in the tokenizer manager process traverses large `input_ids` lists: 2.1–2.4 s total per pass in steady state, longest single pause 55–78 ms (on a less-tuned version, one 0.59 s gen-0 pause at the start of the first concurrency level after boot). The measurement records themselves stored rows as GC-tracked lists, which produced a fake 39 ms gen-2 pause; switched to tuples.
- SGLang v0.5.23 `mix_with_running`'s speculative-decoding branch waits for the previous GPU step every time it builds a mixed batch; after switching to an async host-to-device copy, mixed batches with a GPU gap (4, 16 and 32 concurrent combined) went 409–416 → 67, and the host-gap p90 at 16 concurrent went 1.18–1.45 → 0.008 ms.

## 22. Sources of peak memory
- Read peak from `max_memory_reserved` / nvidia-smi, not live tensors. With the order "small blocks first, large blocks later, no cache clearing in between", the cached blocks left by the earlier phase are fragmented (of 3.33 GiB free, only one block ≥ 768 MiB), so later large tensors need new segments; with 48K chunks the run-long peak is 0.7–1.1 GiB higher.
- SGLang v0.5.23 `flush_cache` defaults to `empty_cache=True`. After a flush, the first large allocation of a long prefill goes back to `cudaMalloc`: 3–4.5 times per round, 5–12 ms each, all 8 GPUs stuck in ioctl at once (small, about 0.1 % of wall clock, but nsys inflates it).
- Measured after one round of traffic, peak is about 1.4 GiB higher than on a fresh start (127,480 vs 126,046 MiB), the same in all 3 runs. Measuring peak only on a fresh start underestimates it.

## 23. A fused kernel saturated where the framework cast produced NaN
- SGLang v0.5.23 writes the FP8 KV cache with `cache_v.to(self.dtype)` (`mem_cache/memory_pool.py`, `set_kv_buffer`); PyTorch's cast to `torch.float8_e4m3fn` does not saturate, so 512 becomes NaN. A fused attention kernel in the optimized build converted V with PTX `cvt.rn.satfinite.e4m3x2.f32`, which clamps to ±448.
- On a constructed input (every V element ±512 in bf16) the fused path stores ±448 and the baseline stores NaN. Found by code review; not shown to occur with real weights and real tokens.
- Suggested fix: a non-saturating conversion for V only, matching PyTorch; keep the other conversions. Lesson: when a fused kernel replaces a framework cast, compare overflow semantics, and include |x| > 448, NaN and ±inf in FP8 precision benches.

## 24. The baseline is not run-to-run reproducible
- Baseline, same host, same flags, one launch, three passes (caches flushed before the third). Requests with identical output, at 1 / 4 / 16 / 32 concurrent requests: 1/12, 0/24, 3/48, 2–4/96. At 1 concurrent request this holds even with caches flushed; the earliest divergence is at token 4. At 4 concurrent, measured as common prefix, the baseline agrees with itself on only 0.2–0.35 of 220 tokens.
- The optimized build vs the baseline: 1/12, 1/24, 3/48, 6/96, the same level as the baseline vs itself.
- Cross teacher forcing (84 requests, 18,396 positions): baseline generates → baseline scores: 96.60 % of generated tokens are prefill's top-1, mean NLL 0.2319; the optimized build generates → baseline scores: 97.31 % / 0.2126. Only one baseline→baseline replicate was run, so whether this difference is within noise is unknown. The old rule ("hit rate no lower and NLL no higher than baseline→baseline") passed it, but that rule compares two point estimates: an equivalent build fails it about half the time, and it is one-sided. Use ≥ 2 baseline→baseline replicates with different batching, or a paired bootstrap over sequences.
- The few large gaps of 6–10 nat also appear in baseline vs itself at the same request and position: all are after an end-of-turn marker, where the baseline's decode and prefill already disagree.
- Conclusion: set the whole-engine bar as "the change vs baseline ≈ baseline vs baseline".

## 25. In-batch coupling breaks the "bitwise unchanged" criterion; descendant-perturbation test
- Goal: prove the tree-verify mask does not leak. First criterion: "perturb a node's descendants; if any bit of any other node changes, it leaks". Measured: rows of **other requests** in the same batch were only 19 % bitwise unchanged, max |Δlogit| up to 10.5. The criterion is unusable.
- Second version: perturb only some request rows (the even rows) and leave the rest untouched as an in-forward control. Nodes fall into five classes: other requests / v (the node whose descendants are perturbed) / ancestors / other non-descendants / descendants. 1,036 tests in total, 560 of which had ≥ 2 requests in the batch and allowed in-forward pairing: v's mean |Δ| about 0.11, the same as other requests, paired difference −0.002 (standard error 0.004). Descendants (positive control): median of the per-node mean |Δ| 9.42, argmax on the local rank's vocabulary shard changed in 94.7 %. Conclusion: no leak detected on these samples.
- To prove the bench can catch a bad mask, add a variant that deliberately opens one wrong attention edge.
- An earlier "suspicious wrong token" (the target model's second choice was selected) was finally recorded as a numeric flip caused by batch composition: the same build on another machine, with steps cut differently, did not reproduce it.

## 26. Router with only the fp32 summation order changed: KL readings jump
- The router GEMV moved to a custom kernel, fp32 throughout, but with fewer split-K pieces than the cuBLAS path it replaced and so longer accumulation chains: error vs FP64 about 2× before (median 2.9e-6 vs 1.5e-6); on synthetic data 0 / 20,568 rows routed differently.
- Whole-engine teacher-forced KL at the output positions ("decode KL") 0.01058 → 0.01152 (+9 %), at the last prompt positions ("prefill KL") −2 %. Another version with 6 splits had even smaller error than before (0.98e-6) yet the highest decode KL (0.01237).
- Per-position pairing: changed positions split half positive, half negative, median |Δ| 5e-7; 64 % of the total difference came from 10 positions in one or two sequences; with another summation order the jump moved to a different sequence. This is trajectory noise from switching experts at near-ties, not a precision signal.
- A misjudgment along the way: "decode KL" was assumed to measure verify at batch size 1, so this GEMV, which only affects batch sizes ≥ 2, was declared "not on the path". In fact teacher-forced KL runs prefill, and short sequences on the custom sequence-parallel prefill path have M ≤ 256 per GPU, which hits exactly this GEMV.
- Final approach: replicate cuBLAS's split-K count at each M; the KL file md5 matched the pre-change build, and most of the speedup was kept.

## 27. Truncated top-K "KL" goes negative and is read as "about 0"
- A dedicated probe for a pruning change computed `Σ p·log(p/q)` over top-20 only, filling missing tokens with the other side's smallest top-K value. Overall mean −6.61e-6, reported as "KL ≈ 0".
- Recomputing 14 of its expanded positions: old estimate mean −2.63e-5; truncated probability mass mean 0.56 %, max 1.94 %; with a shared tail bucket added, mean 8.02e-6, which is only a lower bound on the full KL. The full TV mean lies in [0.00136, 0.00690].
- The same probe sent requests sequentially, flushed after each, generated only 1 token, and went up to 32,101 tokens, shorter than the real chunk (49,152): it covered no cross-chunk prefill, no extend after a cache hit, and no mixed step with verify rows.
- In another bench, top-1 Δlogprob recorded tokens missing from the other side's top-5 as −99, creating an "outlier" with |Δlp| = 96.

## 28. Shadow mode caught an in-place modification that unit tests missed
- Change: the draft block's embedding looks up only the bonus column; mask rows are written once into the graph input buffer and reused afterwards.
- The single-GPU unit test passed. The in-engine shadow comparison (every call computes both old and new paths and compares elementwise) caught a difference: the draft model adds to the input buffer in place as a residual, so the "write-once" mask rows no longer hold their original values.
- The fixed version: 14,500 shadow comparisons, 0 differences. A fused lm_head was shadow-checked the same way: about 15.7K logits / argmax comparisons on each of 8 GPUs, 0 differences. Its first version's argmax picked the first NaN when it met NaN (the baseline never picks NaN), later fixed; semantic differences like this need dedicated NaN / inf / tie inputs.
- Sensitivity of in-process comparison: a last-layer pruning change measured a mean KL difference of 4.2e-6 in-process with identical batching (34,854 rows, single-point max 0.019); the cross-engine noise floor is about 1e-2. This is one effect size, not a calibrated minimum detectable difference.

## 29. Two precision losses caught by the three-way bench
- Fused norm (≤ 32 rows take the cluster kernel; real kernel on 4 GPUs and on 1 GPU, real norm weights): the pre-norm sum of squares was accumulated in one pass using the expanded "residual + branch" form, with statistics on the **unrounded** branch, while the value written back to the residual stream is bf16-rounded. On random inputs 0.35–0.41 % of outputs are off the nearest bf16 (baseline 0.002 %); on inputs where the branch opposes the residual and cancels it to 1/10 or 1/100: 11.9 % / 9.4 %. Reverting to two-pass statistics matched the baseline's distribution.
- FP8 attention changed the key scan direction to old → new: the BOS sink raises the running max first, so later keys' FP8 P values fall into the e4m3 subnormal range.
  - First reported as "only +0.44 % on synthetic input with a sink" and taken as fine. The error: the FP64 reference did not quantize q to e4m3 (it skipped the baseline's rounding point); with a same-basis reference it was +6.3 % (11 of 12 cases worse).
  - Synthetic sink (position 0 scores 10 logits above the mean of the other keys): 36/36 cases worse, median 1.83×, max 2.86×; the effect starts at about 8 logits.
  - Replay of deep-layer real activations (layers 33–61): median 1.13×, worst 1.91×.
  - Lesson: the reference keeps rounding points and inputs include a sink; real activations confirm severity. Changing the scan direction back to new → old (as in SGLang's FA3 path) returned to the baseline's level.

## 30. Collective injection tests: only a positive control proves the bench works
- Background: a custom all-reduce barrier changed from a per-block SUM counter to per-source sequence numbers. Goal: prove the new barrier does not read stale data when one rank is late.
- The first harness issued one all-reduce per iteration and could not even trigger the positive control (the old SUM barrier): the loop took about 450 µs per iteration, longer than the injected 200 µs delay, so the fast rank never reached the next call. With 4 back-to-back calls per iteration, the positive control's victim was wrong every time (4,000 / 4,000).
- For the 256 KB graph path under the positive control, host-side checks found 0: the late store had already patched the in-place buffer before the check. An in-kernel sentinel scan caught 48,000.
- Positive control in the engine (one run at 4 and one at 32 concurrent requests): 29,398 stale-read records, about 15.17 million sentinel lanes; clients finished normally with no timeouts, so the error was fully silent; the only indirect sign was acceptance length 4.08 vs the normal 3.8.
- New barrier: 126,976 injected calls, 0 sentinels, 0 hangs.

## 31. Counterexamples to fast-path guards
- CPU guard tests that extract functions via AST and run them with stubs: of the first batch of 25 counterexamples, 24 held on the version under test, including: unified memory pool still admitted; FP16 / FP32 default dtype admitted while the kernel reads BF16; eps hard-coded to 1e-5 in the kernel; FA4 backend admitted as FA3 with Q cast to e4m3; NGRAM verify with `custom_mask` treated as a chain mask; early return when context parallelism is on; partial batches throwing on GPUs with 114 / 78 SMs.
- Guard tests can be wrong too: with incomplete stubs no fast path is reached at all and everything "falls back to the baseline path", which was read as "fixed". So each item first runs the default config, which must reach the fast path; otherwise the item is judged ERROR.

## 32. The final failure-mode battery
- Setup: before release, the same ~200 probe requests went to the optimized build and to the baseline (SGLang v0.5.23), each from a cold start, grouped as in SKILL 3.1. The model's context limit was 131,072 tokens.
- Results by group (optimized build vs baseline):
  - degenerate prompts (10): KL at the first output position ≤ 1e-2; on the repeated phrase ≤ 1e-5;
  - short prompts, short extends on a 60K cached prefix, full prefix hits, lengths just around internal thresholds 64…8,193 (118): first-position KL ≤ 4.5e-2; greedy on the short extends 32 / 32 tokens identical;
  - input logprobs over 60K (from position 0), 100K (from 50K), 30K (only the last position), 4 × 20K at once: per-position KL mean 4.4e-3–8.1e-3, p99 0.08–0.13;
  - 4 of 8 streams dropped after 3 s, a 100K prompt dropped mid-prefill, then a new request: normal;
  - decodes with temperature / top-p / top-k / min-p / penalties / `min_new_tokens` / stop strings while a 40K greedy prompt arrives; 4 × `min_new_tokens` 220; `max_new_tokens` 1: all completed;
  - chat endpoint (long multi-turn messages, special-token strings in the content, "hi"): prompt token counts 9 / 9 identical;
  - 32 distinct 113K prompts at once (about the whole KV pool): 32 / 32 completed (admission queued them; no retract); 4 of them resent with 50 more tokens, prefixes loaded back from the host tier: greedy 64 / 64 tokens identical;
  - greedy generation ending mid draft block while logprob requests joined and left and 30K prompts arrived: 12 / 12.
- All 199 requests returned 200, health was OK after every group, 0 tracebacks and OOMs, peak memory +0.4 GB over the baseline, and the fixed fingerprint (md5 of a teacher-forced logprob file at 1 concurrent request) was identical before and after the battery.
- What it found: right at the context limit, a custom attention backend's verify path clamped the history to the page-table width − 8. With input 131,063, the verify positions whose prefix exceeded 131,064 had per-position KL mean 1.00 (max 5.90) against the baseline and greedy output diverged at the 5th token; the first output position, computed by prefill, was normal (3.7e-5). After the fix, 7 / 7 tokens matched the baseline with and without tree verify (5 / 7 before). Four 130,900-token requests decoding next to a stream of short prefills (mixed steps inferred from timing; the engine has no counter): 170 / 170, 169 / 170, and 144 / 170, 143 / 170 that drifted on near ties before the limit region (case 13).
- Forced retract: the pool was shrunk to 1.2M tokens and 32 prompts of ~32K tokens each asked for 9,375 new tokens: 80 retract log lines, 32 / 32 completed, then 8 / 8 reusing their prefixes. Output KL of 4 tracked requests, alone vs under pressure: mean 0.006–0.012 (baseline 0.003–0.006, 16 retract lines; it also took 202 s vs 78 s).
- Outliers that were not defects: a stop string hit one token early because of a near tie (0.67 / 0.26 on the baseline vs 0.49 / 0.44, same two tokens); one position chose a different end-of-text token with identical text; a top-5 logprob metric counted a token outside the top 5 as −99. Per-TP-shard logprob differences over 8,818 positions had medians ≈ 0 on every shard, ruling out a vocabulary-shard bias.
- Other configurations: a tiny Llama config with dummy weights (fixed seed), TP 1, chunk 256 with mixed steps, shortest-prefill-first and the prefill delayer: 41 / 41 outputs bitwise identical between the baseline and the change. A context length shorter than the optimized build's own warmup input made the engine fail to start until that warmup capped its input (case 5).

## 33. Forward progress with few free SMs
- Background: an early MoE kernel needed its whole grid co-resident and was replaced. A rare hang (1 in 8 transitions to 32 concurrent requests) left a core dump inside a custom all-reduce barrier with a kernel launched early by PDL also resident. A GEMM gated on a flag that another kernel sets has to leave SMs for that kernel: giving up 2 of 132 cost +0.8 % at 4,096 rows.
- Test (one H200, 132 SMs): launch 132 − spare pressure CTAs, spare = 1 / 2 / 4 / 8, each requesting the maximum shared memory (232,448 B) so it has an SM to itself, and each recording its SM id in host-mapped memory. Submit the chain under test only when all have started on distinct SMs. A pressure CTA exits on a host release or its own deadline, never by waiting on the stream under test.
- Chain under test: four MoE calls (empty, partial and dense routing) per token bucket, 8 buckets from 4 to 2,048 tokens plus each M − 1, graph and eager, behind its real PDL producer (early signal, late write).
- Result: 82 chains, 328 MoE calls, all completed with zero output difference from the unpressured run. Only 66 chains count as passes: they finished with every pressure CTA still resident (start < chain start < chain end < exit, checked per CTA). The other 16 finished after the pressure deadline had released the SMs, which says nothing about forward progress under pressure. They were slow, not hung (2.7–18 s per chain with one SM free against a 2 s deadline): re-run with 10 s and 30 s deadlines, every bucket finished under full pressure with one SM free, in graph and eager mode.
- Positive control: a deliberately unsafe barrier over a 132-CTA grid, 8 of 8 runs: 64 CTAs started, none passed until the pressure was released, then all passed.
- Limits: one GPU and one driver, no cross-rank communication; occupancy is observed from SM ids and timestamps, not guaranteed by the scheduler. Not covered: the 2-CTA-cluster variant used above 2,048 tokens. Record whether each target started, and check first that its block or cluster fits in the free SMs at all: if it cannot start, the stall belongs to the setup, not the kernel.

## 34. Stand-alone wins the engine did not keep
- A pooled GEMM with larger clusters: alone −0.30…−0.68 µs per layer; in its real segment, where it runs on the main stream while the router runs on a side stream, +1.05…+2.48 µs per layer at M = 4–64 (one GPU, variants alternated). Inferred cause: the two cluster shapes no longer fit one SM group together, so one waits for a second wave. The whole-engine A/B at 4 concurrent requests had been negative in 6 of 8 pairs.
- A router GEMV on 96–128 CTAs was a gain in a single-GPU harness; in serving it slowed the concurrent 132-CTA all-gather by +118…+326 µs per step at batch sizes 21–30. The harness's all-gather stand-in ran one CTA per row and finished in ~2 µs. A stand-in that keeps every SM busy for ~9 µs reproduced the slowdown (+6.3 µs per layer at one M) and showed a 128-CTA variant of the neighboring GEMM losing 3–6 µs. It still predicted −1.7…−2.8 µs per layer for a 48-CTA router that measured +1…+5 µs in serving: the bench screens, the engine decides. A 32-CTA variant gained in serving (−220…−231 µs per step).
- A relay kernel: 6.85 → 2.08 µs alone, slower in serving, where its copy queued behind a host-cache copy. A fused prefill MoE: +5–15 % in the harness, −2.5 % in serving, with more graph memory. A gated copy: −28.5 µs per 32K-token layer, −0.13 % (standard error 0.17) in the engine.
- L2 prefetch that wins alone and loses in the engine → `engine-design` case 26. A successor's early start blocked by the predecessor's shared-memory carveout → `sm90-hardware` §7.5.
- What the bench needs: the real predecessor and successor on their real streams, with the same PDL attributes and shared-memory carveout; the concurrent side-stream kernel; an aggressor that holds SMs as long as the real neighbor does, a read-based L2 flush, and an L2-evicting reader alongside the timed chain; all GPUs loaded so the clock matches serving. Compare the whole segment against the baseline segment, not the kernel alone.

## 35. Host-CPU contention under the production CPU binding
- A build timed out 3 of 3 times at 4 concurrent requests in a deployment whose pod pins ranks to few CPUs; on another host it passed at 32.
- Reproduced only after pinning the scheduler processes as that pod does (4 ranks on 8 CPUs): a cold run at 4 concurrent requests took 117 / 120 s, against 40.6 / 38.3 s with `OPENBLAS_NUM_THREADS=1`.
- Cause: a replica-planning job had moved to a background thread that ran numpy matrix products while serving. Each scheduler process had loaded BLAS pools with 126 worker threads (306–310 threads per process, 180 with the pools capped), about 1,000 extra spinning threads over 8 processes, competing with the schedulers' main threads.
- Why it was missed: the earlier CPU emulation only reduced the core count, and only at 16 and 32 concurrent requests; the slowdown was first dismissed as too small to matter.
- Fix: capping the pools left the plan bitwise identical; the shipped fix was a BLAS-free planner, after which the deployment check passed. The pools explain roughly 80 s per run; the full timeout was never reproduced.

## 36. Silent fallbacks and no-op patches
- A packed 6-bit weight-scale path falls back to a library kernel per layer, with no log, whenever a scale lies outside {0} ∪ [2, 448]. It was validated on a stand-alone kernel benchmark's synthetic weights; the real checkpoint was checked only later (0 scales out of range).
- A small-batch kernel change saved 0.35 ms per 32K-token forward in isolation and was a no-op on the served path.
- A memory fix was guarded by a condition that is always false with the target GPU's parallel layout; a whole-engine A/B was already measuring it when a reviewer found it.
- Remedy: a counter per fallback reason, printed at load time for every layer of the real checkpoint, and a hit counter per patch point asserted non-zero in every test (case 6).
