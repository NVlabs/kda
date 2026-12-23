# MoE expert parallelism: balancing, replicas, per-batch expert borrowing, communication

**When to read this file**: you are changing MoE load balancing under expert parallelism (replicas, placement, per-batch work splitting), communication around the MoE (all-reduce, dispatch / combine, routing handoff), or considering a different parallel layout or an external mega-MoE design. Read SKILL.md 1.1 first (the three kinds of "removing waiting" and how they realize), then this file. It holds design rules; numbers and history are in cases 1–6, 33, 34. Kernel internals, NVLink primitive latency and the PTX memory model belong to `sm90-hardware` (§8, §11).

Where the numbers come from: 8×H200, EP8, 256 experts top-8, each route RMSNorm'd before the weighted sum, NVFP4 weights run as W4A16; multi-turn agentic corpus. Balancing gains depend on the routing distribution; re-measure on a new workload (case 2).

## 1. Measure first, then decide whether to balance
- Decode: the all-reduce after each MoE layer waits for the busiest GPU. Measure per-layer "slowest − mean" (after subtracting benchmark-harness drift) and explain it with a load unit of "64 per tile + 1 per row". Once the residual is at the noise floor (0.6–1.0 µs), adding terms does not reduce it further. GPU clock affects decode by < 0.5 %. → case 1
- Prefill: split the per-GPU wait variance into per-batch / static / GPU-speed parts. Here the per-batch part far exceeded GPU speed, so "balance by GPU speed" alone was estimated at only about +0.1 %. → case 1
- Before attributing, compute two correlations: wait autocorrelation between adjacent layers, and correlation with GPU speed. ≈ 0 means per-batch routing error, not a hot GPU.
- Compute the remaining balancing headroom first: from recorded routes, compute offline how much busiest / mean can still drop; stop if < 1 % (empirical threshold).

## 2. Split work by the current batch; do not learn a global placement
- Choose replicas from this batch's counts, not from history; replicas chosen from prefill make verify worse. → case 2
- Hotness is predictable within a session and unpredictable across sessions. Learned placement shrinks sharply as corpus diversity grows; evaluating on a homogeneous corpus overestimated by 4–6 percentage points. SGLang's EPLB (`srt/eplb/`) is in the "rebalance from statistics" family. → case 2
- All ranks run the same deterministic greedy on the same exchanged counts; do not broadcast the plan (§5).

## 3. Large M: per-batch expert borrowing
- Method (large sequence-parallel prefill forwards, ≥ 769 rows): for each batch, from the exchanged counts, each greedy step hands **one whole** home expert of the busiest rank to a rank with a free staging slot (the one that minimizes the new maximum); at most 2 borrowed experts per rank. The borrowing rank computes that expert's rows for this batch. An earlier version that moved shards of an expert fragmented tiles and was replaced. → case 3
- How the weights arrive: a helper warp in the receiver's MoE kernel copies the borrowed weights, through peer addresses mapped with CUDA IPC, into a 55 MB staging slot on the GPU (fits 2 whole experts). The copy overlaps local compute; borrowed tiles are computed last.
  - The copy must be hidden: with 8 concurrent copy-engine pulls measured in isolation, the slowest receiver per layer has p50 356 µs; if exposed it eats the whole gain. In serving at ≥ 2,049 rows the pull is off the critical path.
- Cost: the split plan is on the critical path (25–28 µs per layer). Prefetching weights earlier and adding tile passes both failed to help.
- Preconditions: the caching allocator must not use `expandable_segments` (CUDA IPC requires this); if it does, fall back to no pulling, checked at startup. Swaps happen only between forwards, with an all-rank barrier at the end of each MoE layer; swaps and pulls do not overlap.
- Choose the method by row count, judged on time and energy (when power-limited, energy is time): decode-sized forwards use the in-kernel plan with pre-copied replicas (§4); small prefill forwards a static replica table, since borrowing there costs the average rank more than it saves; large prefill forwards borrowing, which beats replicas on time at a small energy cost. The split was at 256 and 768 rows here (case 3); re-check it on your configuration.
- Static replicas pay only while KV is not the limit (case 4).

## 4. Decode: only pre-copied replicas help
- When reading weights is the limit, pulling from a remote GPU does nothing: the source GPU still reads those bytes from its own HBM, so nothing is offloaded. Splitting an expert by token was ruled out (both GPUs read the weights once each). Splitting a hot expert in half along N would save only 0.6–0.8 µs per layer in theory; not built.
- The replica plan runs inside the kernel: warp 0 of every CTA redundantly computes the same greedy plan (1.4–2.5 µs), and meanwhile prefetches the **second wave** of weights into L2 (prefetching the first wave is worse: a request flood).
  - Hoisting the plan into a single-CTA kernel on a side stream: MoE −1.7…−3.2 µs, but the plan kernel itself is 2.0–3.1 µs; engine throughput unchanged (within noise).
- Price replica slots in memory (about 1.9 GiB per slot here, about −373K KV tokens per slot); from the 7th slot on it did not pay. With tuned flags, removing the 6 slots cost 3.92 / 1.10 / 1.15 % throughput at 4 / 16 / 32 concurrent requests (single run); with SGLang's default flags, where KV was the limit, they took ~11 GB per GPU (KV −32 %) for +0.5…1.5 % at 1–16 and −3 % at 32. Replicas help weight-read-bound decode while KV is not the limit. → case 4
- Check that the replica placement formula yields no duplicates. Add asserts: replica experts are all distinct; homes on the same holder are distinct and ≠ the holder. → case 4

## 5. Plans computed redundantly on each rank: inputs must be bitwise identical (SKILL.md 2.4)
- Exchange global expert IDs; each rank maps them to local after receipt. Do not exchange the local expert ids the router outputs. Sample each sender's quantity once, then exchange.
- Placement and numerics: moving or replicating experts is bitwise-neutral only if the reduction does not depend on placement. If ranks pre-sum their local routes before the all-reduce, a move regroups the sum, and the rank's tile composition decides whether a route's output is fp32 (split-K) or bf16, so a moved route can round differently (285 of 2,440 outputs differed). Expected fix, not measured: one row per route, summed by the owner in a fixed order. → case 34
- How a placement module can do it: counts and the clock row are all-reduced (MAX) together, and all ranks decide from the same result. It checks every 32 forwards; the result is read back via pinned memory one check later (so the scheduler thread does not wait on the GPU, SKILL.md 6.2).

## 6. Clock jitter when power-limited = a sync tax
- When power-limited each GPU's clock jitters independently, and an 8-GPU barrier waits for whichever is slowest at that moment (numbers → `sm90-hardware` §3).
- Fix: weight the work split by each rank's measured route-phase time, obtained by exchange (all ranks read the same row). GPU-speed weights only fit on top of per-batch borrowing; splitting by GPU speed alone was estimated at ≈ +0.1 %. → case 5
- Cross-GPU claiming (work stealing, ring task pools) is net negative under realistic skew:
  - MoE ring pool: busiest − mean drops 20–34 µs, but each GPU's mean rises 43–67 µs; step time +0.46…+0.65 % (one tile is about 39 µs of work, too coarse).
  - Attention work stealing pays only when skew is in milliseconds. The real implementation added 100 → 230 µs per call (after a baseline change; cause not separated); negative in 6 of 6 pairs.
  - Measure with small, real skew; large artificial skew overstates the gain.

## 7. MoE communication
Numbers for every line: case 6.
- At small M, cut kernels and kernel boundaries (handoffs from one kernel to the next), not bytes: each communication kernel costs a few µs fixed plus about 1 µs per boundary.
- **All-reduce structure**: the two-phase form (write → barrier → switch-reduce read → fan-out → barrier) is bandwidth-optimal (reasoned, not measured). Writing to all GPUs in one step from the MoE epilogue (`multimem.red/st`) multiplies per-GPU inbound traffic by about the GPU count; bf16 `red` results depend on arrival order.
- **"Fusing the all-reduce into the MoE" means three different things**: into the MoE epilogue, which at best tied a standalone all-reduce triggered by PDL at the MoE tail (the last rows finish late and ≥ 2 hops remain); reduce-on-read in the downstream GEMV, which repeats each reduction once per column CTA (ruled out); sunk into the GEMV after the experts (never built).
- **Producer push** straight into the downstream all-gather plane saved µs per call and nothing measurable end to end: not worth maintaining a custom protocol.
- **Routing handoff**: each rank pushing its own routing rows into every rank's symmetric buffer, then one barrier, replaced cat → all-gather → copies: several times faster per layer, a smaller graph pool, bitwise.
- **Dispatch / combine**: pull each full row once per (token, GPU) pair, and push each expert result straight from the epilogue staging to the token's owner; the push paid more. Pre-merging on the expert GPU saves few bytes when each route is normed first (partial sums need fp32).
- **Push order**: rotate destinations (or pull order) by rank so senders do not collide at one GPU's ingress.
- **Persistent MoE kernel and communication**: a persistent MoE kernel at 1 CTA/SM blocks SM-based NCCL; copy-engine transfers (torch symm-mem) can overlap with it and can also go into a breakable graph.

## 8. Changing the parallel layout / external designs
- TP-MoE (experts split along K) requires no per-route nonlinearity on expert outputs before the weighted sum. A model that RMSNorms each route before the weighted sum does not qualify: the all-reduce payload grows 8× (calculated, never built). → case 33
- Reduce-scatter + all-gather instead of all-reduce: wins for prefill; loses for decode at small M (at M 129–512, NCCL all-gather 25–34 µs ≥ the GEMM time saved; reduce-scatter + all-gather-with-norm 4.5 + 9.9 µs vs all-reduce-with-norm 6.9 + 3.9 µs). → case 16, case 33
- Decode two-micro-batch overlap (TBO / SBO): not done. Small-batch decode on one node is limited by weight reads; splitting a batch in two reads expert weights twice. Prefill is power-limited, so overlap saves no joules.
- Moving an external megakernel / single-kernel design into serving: in one verify-shape comparison it was only 0–8 % faster, and it needs an extra reordered weight copy (GB scale; each GiB ≈ 196K KV tokens for the measured model, about 6 % of its KV pool). Compare separately for decode / verify, long prefill, weight format, and whether per-route norm is included; do not rule out a whole class of implementations from one shape. → case 33
- FlashInfer / DeepGEMM-style mega-MoE: a fixed 2–3 cross-GPU barriers per forward and no handling of cross-GPU skew (the slowest GPU sets the pace). → case 33
- Off-the-shelf W4A16 / FP4-weight MoE libraries: comparison by library, weight format and shape → `sm90-hardware/reference/w4a16-moe.md`.
