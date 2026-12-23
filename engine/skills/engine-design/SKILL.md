---
name: engine-design
description: >-
  Design knowledge for LLM serving engines, mostly multi-GPU: which directions paid off or measured negative, and
  where changes go wrong. Covers MoE expert parallelism (balancing, replicas, per-rank plans, communication), in-engine
  speculative decoding (token trees, verify inside prefill steps, KV commit under overlap scheduling), chunked
  prefill and mixed steps, KV, sliding-window and CUDA graph pools, sync placement, host overhead, kernel choice, and
  chains of small or memory-bound kernels (fusion, PDL, weight repack, weight prefetch). Use when changing these parts,
  when a step is made of many few-µs kernels, or when judging a direction. Not for: profiling (engine-profiling),
  pre-ship checks (engine-checklist), writing one kernel's body (KDA hardware and kernel profiling skills).
---

# Engine design: which serving-engine directions pay, and where changes go wrong

The lessons apply to engines with a scheduler loop, chunked prefill, CUDA graphs and TP / EP across GPUs; the examples come from one multi-GPU SGLang deployment, and for small kernels (§7) also from a single-GPU one (`cases.md` has the setups and details, `reference/sglang.md` the code map). Numbers are orders of magnitude. "Throughput" is output tokens/s per GPU at the stated concurrency; "power-limited" means GPUs at their board power cap, where time follows energy.

| File | When to read |
|---|---|
| `cases.md` | the numbers behind an item, what happened, why something failed ("case N") |
| `reference/sglang.md` | example code map: where these mechanisms live in SGLang v0.5.23, how to hook in, known inefficiencies |
| `reference/moe-ep.md` | MoE balancing, replicas, per-batch expert borrowing, MoE communication, parallel layout |
| `reference/spec-decode.md` | verify (chain, tree, inside mixed steps), draft sources, draft models |
| `reference/small-kernels.md` | many few-µs kernels, or a slow chain of them: fusion, PDL, weight repack, prefetch, and when each helps |

## 1. Choosing a direction

**1.1 "Removing waiting" pays differently by kind**: when all ranks stall together (JIT, engine-wide gaps), throughput loss ≈ the gap time; a fixed round trip every rank takes pays about ×0.75 of the removed time when power-limited (estimated); when fast ranks wait for the slowest, only less work on the slowest rank helps (case 21). When power-limited a waiting GPU draws little power, so overlap and gap filling pay far less than doing less work (case 26).

**1.2 An extra kernel or side stream that "fills idle gaps" wins on one GPU and is zero or negative in the engine**: its launches, dependency edges and SM / bandwidth use are invisible to a single-GPU bench (case 26; how to test: `engine-checklist` 2.7).

**1.3 Changing the parallel layout is rarely a cure.** Sharding experts along K multiplies the all-reduce payload by the number of routes per token (8 here) when each route is normalized before the weighted sum (calculated); in weight-read-bound small-batch decode on one node, two micro-batches read expert weights twice (case 33).

**1.4 When time to first token (TTFT) is an objective, rank prefill work by its share of TTFT, not of GPU time**: three prefill ops at about 1 % of GPU time each took 13–20 % of p90 TTFT at one concurrent request (`engine-profiling` §10 and its case 21).

## 2. MoE expert parallelism (details → `reference/moe-ep.md`)

**2.1 Decompose "waiting for the busiest rank" before balancing**: split per-layer "slowest − mean" into per-batch, static and rank-speed parts; a wait uncorrelated across adjacent layers and with rank speed is routing error, not a slow GPU (case 1). Stop when offline replay of recorded routes shows < 1 % headroom (`reference/moe-ep.md` §1).

**2.2 Within one NVLink node, balance by the current batch's routing, not a learned global placement**: replicas chosen from this batch reached busiest / mean 1.016–1.019 vs 1.08–1.18 from any history (offline); learned placements shrink when the corpus changes (case 2).

**2.3 Choose the technique by rows per forward** (one NVLink node): large prefill forwards use per-batch expert borrowing, where under-loaded ranks copy whole hot experts, overlapped with local compute, and compute their rows (+3.8…5.2 % at 16–32 concurrent requests without learned placement, case 3); in weight-read-bound decode remote pulls offload nothing; only pre-copied replicas help, and only while KV is not the limit (case 4).

**2.4 A decision computed independently on every rank may only consume bitwise-identical inputs**: a local clock, pointer alignment or allocator state in a MoE plan, path choice or chunk cut makes ranks diverge (wrong output or hang). Exchange first, then decide (cases 34, 10; how to test: `engine-checklist` 4.3).

**2.5 Moving or replicating experts is bitwise-neutral only if the reduction is placement-invariant**: pre-summing local routes before the all-reduce regroups the sum when an expert moves, and the new rank's tile mix can switch a route between fp32 split-K and bf16 output (285 of 2,440 outputs differed). Expected fix (not verified): one row per route, summed by the owner in fixed order (case 34).

**2.6 When power-limited, per-GPU clock jitter is a sync tax**: every barrier waits for the momentarily slowest GPU. Weighting a per-batch MoE split by each rank's measured (exchanged) segment time was worth 0.42–0.44 % throughput (2 seeds); cross-rank work stealing lost (case 5).

**2.7 At small M, MoE communication cost is kernel count, not bytes** (bytes ~18 % at 4 concurrent requests, partly estimated); an all-reduce fused into the MoE epilogue at best tied a standalone one (case 6).

**2.8 Measure routing-dependent gains on diverse traffic, over several conversation groups**: homogeneous corpora inflate them; learned expert placement gained less at each step from source code to a six-domain mix (cases 2, 8).

## 3. Speculative decoding (details → `reference/spec-decode.md`)

**3.1 New commit paths: survive slot reuse and count every verify**: under overlap scheduling a finished request runs one more verify after its slot was reused, so tree accept must copy accepted K/V rows to the commit positions rather than rewrite the request → KV-slot table; every new commit path must count its verifies, or the reported acceptance length drifts with that path's share (cases 31, 32; SGLang example: `reference/sglang.md` §2; review: `engine-checklist` 2.5).

**3.2 Verifying fewer rows saves almost nothing**: 2 rows cost 0.71–0.83 of 8. Cost steps up when rows exceed the attention kernel's query-tile height; dynamic verify length is limited by the confidence signal (case 37).

**3.3 Verify inside mixed steps: reserve budget first, fall back per batch.** Mixing running speculative requests into a prefill step only as plain decode rows gains nothing. Appending each running request's draft block to the prefill rows needs one reserved block per running request in the chunk budget and a batch-wide fallback for requests the fused path cannot serve (case 7).

**3.4 Merge draft sources (draft model, prompt lookup) into one tree with unified scoring; calibrate offline replay first.** Every fixed budget split between sources lost. Replaying each recorded position independently overestimated ~2×: calibrate the replay step by step against a recorded online run of the served model (case 38).

**3.5 Evaluate draft sources offline on the served model's own recorded outputs**: corpus text or a proxy model's replies overrate prompt lookup; on mostly-reasoning output it accepted 1.6 tokens per step vs 3.6 for a block draft model (case 38).

## 4. Scheduling

**4.1 When graph coverage changes, the parallel path can change silently**: a predicate that recognizes only the captured batch mode sends eager batches down another path (case 25; check: `engine-checklist` 2.3).

**4.2 A batching delay must count prefill rows correctly and cost nothing when idle**: count prefill rows, not the batch size after mixing; do not reuse one verdict for every request in a pass; no cross-rank negotiation on an empty loop (case 9; check: `engine-checklist` 5.1).

**4.3 Stacked admission throttles compound**: check which throttles the engine already enables before adding one (case 8).

**4.4 Shortest-prefill-first pays by keeping follow-up turns from queuing behind new first turns**; a scheduler that reserved chunk budget for short prefills cut TTFT p90 but cost 5–7 % per-user output speed (case 10).

**4.5 Replay scheduling policies offline in closed loop before building them**: fit per-step-kind costs from recorded GPU step times, using measured medians where a linear fit is off (one such fit doubled a computed gain); validate on recorded runs; write the bound and stop condition first (case 8; replay design: `engine-profiling` tools/README.md).

**4.6 Very short outputs or little new input per turn can make follow-up-turn TTFT worse than the baseline**: small prefills queue behind other conversations' large chunks. Group TTFT by "queued behind a large chunk or not" before judging (case 10; `engine-checklist` case 15).

## 5. Memory pools and CUDA graphs

**5.1 Know when the KV pool is sized before explaining a memory change**: if KV is sized after graph capture, extra graph memory comes out of KV and later buffers add to the peak; graph-pool pre-reservation, graph deduplication and the driver also move the numbers. Record the switches that set these with every KV or peak number (case 22; testing graph merging: `engine-checklist` 2.2).

**5.2 The graph pool is set by the transient peak inside the capture region, tensor lifetimes and cross-stream reuse**: with graph-pool pre-reservation on, one large eager temporary in warmup inflates a pool sized from the warmup peak (chunking it: 8.2 → 4.84 GB); allocator blocks are reused only on the same stream; warmup must take the production path. Report graph pool / KV / peak for every graph change (case 13).

**5.3 In piecewise ("breakable") graphs, "inside a graph" is not "capturing"**: an "inside a graph" predicate is true on replay too; for "never on replay" use a flag set only while capturing (case 23; SGLang example: `reference/sglang.md` §3a).

**5.4 Finish lazy state and own baked pointers before capture**: lazy init left to capture fragments the graph pool; a tensor whose `data_ptr` is baked into a driver-API launch, TMA descriptor or graph must be owned for its whole life (case 13).

**5.5 Finer prefill graph buckets depend on the baseline**: a padding token costs ~68 % of a real token; weight that by padding volume and the step kind's share of wall clock. Buckets cost KV and change GEMM shapes, hence numerics, and on a differently built configuration they measured zero to negative (case 12; SGLang example: `reference/sglang.md` §4).

**5.6 Size a sliding-window KV pool from the worst case, not a copied ratio**: max running requests × (window + slack) + chunks in flight; at a fixed ratio, usage peaked at 0.88 of the pool once chunks grew from 32K to 48K (case 11).

**5.7 Write-back to a host KV tier must not issue per-page copies from the scheduler thread**: merge contiguous host slots into one copy and stage at least 4,096 tokens per round (case 36; SGLang example: `reference/sglang.md` §4).

## 6. Sync placement and host overhead (checks → `engine-checklist` 5.3)

**6.1 Put an unavoidable in-forward sync early**: at layer 0 the host is waiting anyway; at the last layer it exposes the next batch's host build as a GPU bubble (GPU idle per run 0.30 → 0.96 s; case 24).

**6.2 Read periodic readbacks one check late**: collective → pinned copy → event → read next time; GPU idle after each read 4.1–4.8 → 0.14–0.18 ms (case 24).

**6.3 Do not re-tokenize the whole conversation every turn**: cache tokenization per chat segment; follow-up-turn TTFT p50 220 → 94 ms (case 19; SGLang example: `reference/sglang.md` §1; entry GIL contention → case 28).

## 7. Small kernels: fusion, PDL, repack, prefetch (details → `reference/small-kernels.md`)

Many kernels of a few µs, common in decode, are often limited by launches, dependent memory accesses and handoffs more than by their bodies. The reference lists the options, when each tends to help, and a cheap check for each.

**7.1 A table of one step's kernels in stream order is a good start**: chains far above the floor of their inputs and outputs are the candidates. Looking for runs of adjacent kernels under ~10 µs found two large gains: decode glue 180 → 12 µs and a plan kernel 423 → 17 µs (case 40).

**7.2 An order that often works: remove, fuse, PDL, repack, prefetch.** Fusion gave the largest gains: three chains ran 2–3× faster in the engine on one GB300 (case 43). Its value depends on how many kernels disappear: all-reduce + residual + norm in one kernel saved 2.1–7.3 µs per layer on one model, with a different algorithm per row-count range, and nothing on another (case 30).

**7.3 Separate kernels chained with PDL** (programmatic dependent launch) **beat one persistent kernel with a global flag** for µs-scale handoffs, and the step that merges partial results did better as its own kernel (case 29).

**7.4 Repack and prefetch are easy to overrate**: a new weight layout can at best bring reads up to a plain read stream's rate (case 44), and L2 capacity bounds prefetch; cross-kernel prefetch won on one GPU but lost in the engine (cases 26, 41).

## 8. Kernel choice (internals, Hopper example → `sm90-hardware` §4–§7)

**8.1 Off-the-shelf low-bit-weight MoE libraries can be far slower than a hand-written bandwidth-bound kernel** (an H200 W4A16 comparison: `sm90-hardware/reference/w4a16-moe.md`); for small-M BF16 GEMMs cuBLAS is hard to beat except when one launch handles several input segments (case 29).

**8.2 When several kernels back one op, choose by a fitted rule plus an explicit override, not runtime timing**: timing is impossible during capture and the kernels are not bitwise equal; fall back to the capturable kernel during capture and test that automatic and forced choices match bitwise (case 29).

## 9. Doing less work

**9.1 Compute the last layer only for rows that produce logits** (each request's last row + verify rows): +1.75 / +1.89 % throughput (two A/Bs, case 23). Kept rows must take the full-compute precision path; in a breakable graph run the last layer as an eager segment, with warmup on the full path (case 14; SGLang example: `reference/sglang.md` §3).
