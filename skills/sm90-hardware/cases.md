# Cases

**When to read this file**: you want to know how a rule in `SKILL.md` was established, under which conditions it holds, and what the counterexamples are.

Setup: 8×H200 SXM, single node with NVSwitch, 700 W cap, driver 580, CUDA 13.0, ptxas 12.4 / 13.0. The workload was a ~800B-parameter MoE served with SGLang v0.5.23: NVFP4 expert weights run as W4A16, attention with FP8 (E4M3) KV and head dim 64 mixing sliding-window and global layers, 8-way tensor / expert parallelism. Kernels were custom CUDA kernels, SGLang's kernels, or public implementations; each case names the variant. Re-measure after changing GPU, driver or shape.

Conventions: "M" or "N rows" = rows (tokens) in one kernel call; "N concurrent requests" = a multi-turn serving benchmark on the same node; "paired engine A/B" = both variants alternated within one engine launch on all 8 GPUs, reporting per-GPU output throughput at each concurrency level; "single-GPU" = a microbenchmark on one H200.

## Contents
1–2 register-file contention and MUFU · 3–5 GEMV and decode MoE paths · 6–7 L2 · 8–9 power · 10, 19, 21, 29 PDL and kernel boundaries · 11–12, 16, 18, 28 ptxas · 13–15, 22 NVLink · 17, 31 judging limits · 20 verify attention · 23 memory model · 24, 27 microbenchmark conditions · 25 copies · 26 clock jitter · 30 clock-scaled memory floors

---

## 1. W4A16 MoE: dequant and wgmma overlap only partially
- Symptom: at mid-size batches the MoE stage compute was slower than reading the weights, and a dozen small consumer-side changes all measured 0. The initial hypothesis: "dequant and MMA run serially because of how the code is written; overlapping them saves 140–170 µs".
- Microbenchmark (smem-resident, 1 CTA per SM, 256 rows × K = 256 × N tokens, two consumer WGs), cycles per stage:

  | | N = 24 | 32 | 64 | 128 |
  |---|---:|---:|---:|---:|
  | Tensor peak 32N | 768 | 1,024 | 2,048 | 4,096 |
  | Dequant only, D | 1,149 | 1,149 | 1,149 | 1,149 |
  | MMA only (two WGs, measured) | 908 | 1,066 | 2,080 | 4,147 |
  | Perfect overlap = max of the two rows above | 1,149 | 1,149 | 2,080 | 4,147 |
  | Model max(32N, D+16N) | 1,533 | 1,661 | 2,173 | 4,096 |
  | Kernel at the time | 1,819 | 1,928 | 2,501 | 4,131 |

- Discriminating experiment: one WG runs N = 128 RS-wgmma alongside, and the slowdown of another instruction stream is measured. LOP3 ×1.95, IMAD ×2.02, FFMA ×1.99, predicate-only ISETP ×1.15, IMAD.WIDE (writes two registers) ×3.29, MUFU.EX2 ×1.27–1.40. Replacing `.f32.bf16.bf16` with `.f16.f16.f16` (inputs and accumulator together; BF16 wgmma has only f32 accumulation) drops this to ×1.05–1.31; scale-d = 0 (accumulator not read) and RS → SS barely change it. So the contended resource is **the register-file write ports used by accumulator write-back**. In this test wgmma itself slowed only 1–3 %; with real dequant in another warp, RS-wgmma slowed ×1.24 / 1.18 / 1.05 / 1.02 at N = 24 / 32 / 64 / 128 (dequant ×1.65 / 1.77 / 1.90 / 1.94), SS-wgmma ×1.08 / 1.08 / 1.06 / 1.02 (dequant ×2.03 / 2.07 / 2.31 / 2.00).
- ncu: at N = 32 issue slots are only 50 % used and no pipe is full; the extra time shows up in stall_wait (51 % → 69–72 %) and stall_dispatch.
- Structures ruled out (all ≤ 7 %): ping-pong across warps, two WGs on a wide and a narrow stream, 4 consumer WGs, wait depth 0 / 2, a separate WG writing dequant results to smem followed by SS-wgmma (for N ≤ 32, SS is itself smem-bandwidth bound).
- Dequant instruction count is already at the lower bound: ~11.5 instructions per 8 weights (4 LOP3 + 1.5 SHF + 0.5 PRMT + 1.5 IMAD + 4 HMUL2). Four families of lossless layouts with fewer ALU operations were enumerated; none has a solution. XOR pre-encoding (verified at load time to be a GF(2) bijection) cut each word from 7 ALU + 2 IMAD to 6 + 2, a 1.1 % gain; moving all shifts to IMAD.HI, or all to SHF, was 1.3–5.8 % slower instead.
- Trimming the consumer loop skeleton: in the decode MoE kernel, 497 → 479 instructions per warp per stage, no measurable change in the whole kernel; in another W4A16 MoE variant, 535 → 503, −0.4 % only at ≥ 769 rows (all 12 points within −0.3…−0.6 %). What remains of the skeleton is almost all uniform / control instructions that write no general register and are not slowed. In the microbenchmark, saving 32–38 instructions per SMSP saves only 0–60 cycles; "≈ 1 cycle per instruction" is only an upper bound.

## 2. Prefill attention: the exp unit can be fed only to ~80 %
- Target was 95 % MUFU utilization (FP8, head dim 64). Measured ceiling 80.5 %; the kernel at a locked clock reaches 78 %, i.e. 97–98 % of the ceiling.
- Model: per iteration, 768 tensor cycles against 1,536 MUFU cycles, and each QK score element writes back 4 accumulator registers (QK 2 + PV 2). 80.6 % = 1536 / (1536 + 86 + 0.37 × 768). Check: switching PV to f16 accumulation (timing only) raises the ceiling 80.5 → 83.5 %; the model predicts 83.7 %.
- Both "write fewer registers" routes were refuted: delegating the row sum to the PV wgmma is −1.6 points, and error on all-negative data becomes 2.6×; skipping the row sum entirely gains only +0.9 points. FMA-polynomial exp (1–2 of every 16 via polynomial) lowers total exp throughput from 76.8 % to 69.6–71.0 %.
- 20+ loop structures, all bitwise-identical, reach 65–77 %. Only an architecture whose accumulators are not in the register file can get past this line.
- A separate set of experiments (whole-kernel time): FA3-style ping-pong is 10–15 % slower (global layers ×0.848–0.867, sliding-window layers ×0.895), equally slow below the power limit (×0.839–0.856), with only ~4 % more hot-loop SASS instructions; the cause is the phase offset between WGs itself. FA4-style polynomial exp (1 of every 16 replaced) is 0.2–2.4 % slower.

## 3. GEMV with x in registers for RS-wgmma: 1.3–1.5× slower at every shape
- Design: tokens as the wgmma A operand, consumer threads load x from L2 straight into registers with LDG, W gets smem to itself. Three independent designs all bet on this structure.
- Measured (cold W, main loop µs; existing kernel takes x and W through smem with SS-wgmma): qkv M = 128: existing 11.0–11.5 vs best alternative 16.4 (all-RS 19.1–19.7); o M = 128: 4.8–5.5 vs 7.3 (one RS block, rest SS; all-RS 9.9–10.0); at M = 216: qkv 15.1–15.7 vs 19.7, o 7.1 vs 9.3.
- Causes:
  1. LDG gets only ~31 B/clk per SM (same per-SM rate at 36 and 108 CTAs; raising in-flight bytes from 32 to 112 KB does not change it); TMA moving the same x gets 63–71 B/clk.
  2. In the SASS seen, ptxas tracks all LDGs on one scoreboard (SB5) and every `WARPGROUP.ARRIVE` waits on it: with A coming from L2, each fence is a full L2 round trip. Prefetch buffers of 2–8 levels did nothing; only covering more blocks per fence helped a little (2 blocks per fence 17 % faster; 4 blocks spilled registers).
  3. Tensor cores are not the problem: RS / SS reach 99–100 % of peak at every shape.

## 4. GEMV with W resident in smem, and K-split reduction
- Upper-bound version with W resident in smem: o M = 128 main loop 4.00 → 4.00 µs, no change at all. Mid-to-large M is limited by x supply: with W traffic and then wgmma removed, streaming x alone still takes 3.0 µs (~43 B/cycle).
- For M ≥ 128 the wall is per-SM smem traffic (TMA writes + wgmma operand reads, 128 B/clk): qkv M = 128 main loop 10.75 µs vs wall 8.3 µs; M = 216 13.0 vs 12.1.
- K-split × reduction (cluster DSMEM, flat L2, two-level) on these shapes: main loop 1–2.75 µs faster, tail 2–5 µs slower; no combination won in the kernel chain. Multicasting x with cluster 2 / 4: +0.2…+1.1 µs; at most 30 clusters of 4 fit, short of 32, so two waves.
- Counterexample, narrow N and long K (another kernel set, chained timing at a locked 1,830 MHz): K-split with an L2 reduction in fixed K order on a 1024 × 40960 projection took 32.3–33.1 / 34.6–35.5 µs at M = 192 / 224 vs cuBLAS 35.5–36.0 / 39.2–39.9, bitwise equal to cuBLAS (which also splits K 8 ways there); at M = 256 it lost (41.3 vs 38.5). On a 1280 × 8192 projection at M = 192–256: 12.8–14.2 vs 13.5–15.1 µs for the existing GEMV. A DSMEM-reduction variant saved ~3K cycles of reduction but was capped by cluster residency (size 4: 30 clusters) and was not measured to the end. K-split that spins across CTAs needs the whole grid co-resident (case 24).
- Prefetching the W that does not fit into L2 during the PDL window: hint prefetch, `.L2::256B` and cp.async keep only part of it; TMA copies into smem keep all of it but saturate DRAM and slow the small kernels before and after (successor `griddepcontrol.wait` 3.75 µs later). It wins only with ≥ 8 µs lead time and below the power limit.
- One variant (W issued by a separate warp) was positive across the whole single-GPU table but about −1.2 % throughput at 4 concurrent requests in a paired engine A/B (after subtracting a measured capture-order bias); the cause was not found.

## 5. Decode MoE: the middle section is at bandwidth, the gap is at the edges
- Each extra active expert adds 6.0–6.2 µs, i.e. 4.45–4.6 TB/s, equal to the same GPU's TMA read stream. The whole gap is in the fixed per-call sections: 12.9–31.5 µs above the model lower bound (bytes read ÷ 4.595 TB/s + 3 µs), 14.1–32.9 µs above the measured zero-compute read stream. Breakdown: zero-task prologue / tail 4–6, last wave 2.3–7, combine 2.4–4, start-up chain 0–3, planning of per-batch expert replicas 3.2–4, and compute-bound hot-expert tiles at 26 / 32 rows 5–10.
- The weight-reading and consumer pipelines are almost equally fast: at 8 rows read-only 57 µs, compute-only 58.5, both 64. A gain on one side cannot be scaled by that side's time; pair the whole kernel.
- The 132 CTAs run in lockstep: everyone reaches an item boundary at once, each boundary costs ~0.75 µs, and the extra boundaries from finer tail slicing eat exactly the last-wave time saved. Issuing the first TMA batch 1 µs earlier made the first segment's data arrive 1.5 µs later (the first 4 stages of every CTA queue on DRAM at the same time).
- Start-up, boundaries, last wave and tail were each tried with ≥ 2 structures; none passed when paired on the real kernel.
- The only net positive: hot items claim their next item 4 stages early (a 1-line change), −1.1…−1.3 % at 1 row.

## 6. Predictive L2 prefetch: wins on a single GPU, loses on the engine
- Method: predict this step's experts from the previous step's routing for the same layer; after attention, a separate kernel on its own stream prefetches 40 MB of weights into L2. Single-GPU decode MoE −0.6…−2.2 µs per call, bitwise-identical.
- The ceiling is L2 capacity: with all weights in L2 the MoE is only 12–15 % faster, but 40 MB covers only 5.7–26 % of one layer's reads, so the byte-proportional ceiling is about −1.4…−1.6 µs, already reached.
- All three versions lost throughput in paired engine A/Bs at 4 / 16 / 32 concurrent requests: 32 CTAs with carveout 100: −1.09 / −0.62 / −0.52 %; 8 CTAs + maximum smem carveout: −2.62 / −1.08 / −0.69 %; 8 CTAs with default carveout: −1.02 / −0.22 / −0.56 %.
  - With 32 CTAs, 40 MB saturates DRAM for ~8 µs and lands on the concurrent router GEMM / GEMV, slowing each by 0.5–2 µs; with 8 CTAs only 0.06–0.45 µs.
  - But capping the DRAM rate to 1/4 barely improved the engine result, and maximum carveout was worse than default carveout at every level. The remainder is attributed (not verified) to one more graph node, one fork / join, and 8 fewer SMs.
- Bulk prefetch is generated by the issuing SM's TMA, ~0.25 TB/s per SM, so a large prefetch must be spread over many CTAs.
- In another MoE kernel, prefetching the **second wave** of weights during planning works (16 rows −2.1 µs); prefetching the first wave is worse (a flood); prefetching 4 segments is no better than 2.

## 7. Write-flushing L2 fakes gains
- An optimization in the fused lm_head kernel ("grouped refill") was 2 µs faster with 8 pipeline stages when cold L2 was produced by a write flush; with a read flush it gained nothing and was removed. A write flush leaves L2 full of dirty lines, adding ~5 µs to any read-bandwidth kernel.
- K/V `evict_first` in another attention kernel: ncu shows it reduces writes, not reads (5.5 → 0.2 MB); the −0.3…−0.9 µs at small batch only moved partial-sum write-back into later kernels, and large batch got slower. No gain under a clean flush.
- Hand-written test programs often flush L2 with `zero_()`; that is a write flush. Read a buffer larger than L2 instead.

## 8. Concurrency and waiting at the power limit
- Two co-resident GEMMs (pre-expert projection ‖ router GEMM, M = 4,085, at the power limit): serial 471.2 µs, two streams 471.5 µs, energy 333 → 322 mJ. At the limit two kernels just split the same power.
- Attention ‖ dense GEMM on two streams 0.999 / 1.000, and 9–23 % slower when split by SM: the cause is that the attention kernel fills the register file and cannot be co-resident with another kernel, not power.
- At 32 concurrent requests, time with no compute kernel running is 6.4 % of wall clock but only 1.5 % of energy at 160 W. A GPU waiting inside a communication kernel draws the same power as an idle GPU (157–216 W, small sample).
- Corollary: gains from load balancing and wait removal must be recomputed in energy; only changes that do less work realize in full. How this plays out at engine level → `engine-design` §1.

## 9. Single-GPU microbenchmarks run in a different power state from the real load
- A zero-compute floor kernel reading 134 MB draws 640 W by itself; an 8192×8192 o_proj at M ≥ 64 draws 693–697 W with the clock dropping to 1.35–1.8 GHz. In the real load the same kind of step draws 678–684 W at 1.875–1.965 GHz; a single request only 379 W.
- Fused lm_head kernel at large M: compute-only 488 W, move-only 603 W, combined it hits 700 W; measured in-kernel ~1,500 MHz vs 1,780 MHz compute-only; back-to-back it measures 0.98 of the energy lower bound.
- A full-layer attention kernel back-to-back runs at 685–691 W, 1,907–1,964 MHz: in this steady state deleting instructions turns into a clock increase (−1.2 %), but locked-clock cycles drop only 0.46 %, and in the real load the gain realizes only through energy.
- Fix: insert `torch.cuda._sleep` after each call in the microbenchmark to lower average power, then subtract the idle time; or compare locked-clock cycle counts. State which basis the report uses.

## 10. PDL: what blocks it
- **`.nc` reads of predecessor output**: `ld.global.nc` / `__ldg` appears in SASS before ACQBULK (`griddepcontrol.wait`) and reads stale predecessor output. This is not a compiler bug: `.nc` requires the data to be read-only for the lifetime of the kernel, so ptxas may hoist it freely. Read predecessor-written data with plain `ld.global`.
- **Conversely** (seen with ptxas 13.0 in one kernel): when a register-form load before the wait was meant to prefetch weights, ptxas placed the wait above the load, so "read weights before the wait" did not hold. TMA, cp.async and prefetch.L2 are unaffected; a control dependency between the load and the wait also keeps the order. Check where ACQBULK sits in the SASS.
- Check: scan SASS for global reads before the first ACQBULK (`tools/pdlcheck.py`). The scan follows program order and can miss early reads inside branches; inspect suspicious spots by hand.
- **Carveout**: when the predecessor uses no smem, the default carveout blocks a PDL successor that needs smem; the successor enters the SM only after the predecessor ends (numbers and side effects in case 21).
- **Registers**: an inventory of one decode step at 4 concurrent requests found ~210 kernel handoffs, median 0.1–0.9 µs each, already at the PDL floor. What blocks successors is registers (MoE kernel 64,512 / 65,536, attention 65,536), or the handoff does not use PDL at all (stream join, small torch kernels).
- **Undocumented early smem release**: H200 has a pair of SASS instructions (USETSHMSZ / FLUSH) that shrink this CTA's smem window after the trigger; a PDL successor CTA lands on the same SM 0.26–0.51 µs after FLUSH. ptxas 13.0, NVRTC and the driver JIT all reject it; only cubin patching works. It can only shrink, not grow. Every warp that may still touch high addresses must shrink first on its own. Shrinking while TMA / bulk copies are in flight kills the context with error 700. Letting one warp shrink while another still writes high addresses silently corrupted 12.84 M words of the successor CTA's smem. In the engine studied no handoff was blocked by smem alone, so the gain was 0; not used.
- **Persistent fusion**: sliding-window attention + o_proj fused into a persistent kernel +5.7 µs (chain at 1 row 19.4 → 25.1 µs); full-layer attention + merge + o_proj +8–10 µs. Each L2 + flag exchange costs 1.5–2.5 µs, more than the ~0.25 µs PDL release in the serving chain; fixing the flag polling saved only 0.2 µs, so the exchange latency itself is the main cause. The original experiment also attributed part of the slowdown to memory contention between co-resident CTAs. The other half of the cause (delayed SM release) is in case 19.

## 11. ptxas silently serializes wgmma
- Accumulator not initialized, zeroed by a runtime scale-d predicate → ptxas 12.4 reports C7515 for every wgmma. Fix: zero outside the loop, scale-d always 1.
- Any non-wgmma write to the accumulator inside the loop → C7515, all wgmma serialized.
- In attention, a PV wgmma in flight across the loop back edge → C7514 / C7515; ptxas put the two P halves in the same 4 registers → everything serialized. Fix: a separate PV and a separate commit group per half.
- Extending a MoE template's item-width instances from ≤ 14 to ≥ 15 (padding columns) → C7512, 0.6–9 % slower. The threshold holds only for this set of instances and this compiler.
- Not draining between stages inside the loop (a wait<1> chain across stages) → C7511; both microbenchmark and full kernel 40–60 % slower.
- Moving the per-segment loop body into a `__noinline__` function → the wgmma in the loop serialize.
- A prefill MoE kernel with 5 TMA ring slots, which does not divide the main loop's 4-step unroll → C7513, all wgmma serialized (reproducible by compiling alone, without running).
- A GEMM whose accumulator was written inside a branch → C7520, all wgmma serialized. So the warning range to grep is C7510–C7520.
- NVRTC does not print these warnings by default; add `--ptxas-options=-v` and read the program log, or offline use `nvcc -Xptxas -v` of the same version. Then count QGMMA / HGMMA → `WARPGROUP.DEPBAR` pairing in SASS (`tools/kcheck.py`, `tools/sasscmp.py`).

## 12. ptxas register-reassignment miscompile
- In attention, the Q wgmma A-fragment registers are loop-invariant; with PV accumulating into an accumulator carried across iterations, ptxas reassigned those registers to P computed inside the loop. Hit in two attention kernels, deterministically on every sliding-window batch of 4–15; no minimal reproducer was built and the ptxas version was not recorded. No warning of any kind, wrong results. Observed once; the ptxas version was not recorded.
- Workaround: keep Q in smem and load it inside the loop each time.

## 13. Large broadcast: single-source multicast is slow
- Setting: one GPU holds almost all r rows of an FP32 [r, 8192] tensor and must send it to every GPU. Originally an NCCL all-gather received 8 copies and kept 1.
- Single-source NVLS multicast reaches only ~85–100 GB/s. Switched to two phases: the owner unicasts 7 slices of each row into every GPU's staging buffer and multicasts its own slice; each other GPU waits per row, then multicasts its own slice (8 sources concurrently). Standalone kernel: r = 121 142 → 31 µs, r = 205 202 → 43 µs, r = 241 228 → 49 µs.
- Remaining gap: the row flag is `st.release.sys`, whose cost grows with the GPU's total in-flight remote writes (32 KiB per CTA; with 1 / 8 / 64 / 128 CTAs of multicast in flight 2.0 / 3.2 / 20 / 33.5 µs, of unicast in flight 1.8 / 1.9 / 5.7 / 8.2 µs; empty release 1.8 µs), so the first flag only appears at ~10–12 µs.
- Ruled out: fine-grained (row, slice) pipelining, capping in-flight data, a dedicated flag-sending warp, multiple multicast objects (per-source ceiling unchanged; tested on 4 GPUs only), copy engine + stream memory operations (fixed ~130 µs).
- Not usable: −0.0 / NaN as a Lamport sentinel (changes bit patterns or misfires; acceptable only where the reader normalizes, e.g. an all-reduce folding −0 to +0); data + tag in the same 16 B vector store (PTX does not make a vector store single-copy atomic).
- The kernel uses 32 CTAs: the fewer SMs a communication kernel occupies, the less the resident GEMM after it is delayed.

## 14. NCCL small messages and all-reduce choice
- Replaced with custom one-hop kernels (all bitwise-identical to NCCL, CUDA-graph capturable, PDL launch):

  | Call | NCCL ring LL | One-hop kernel |
  |---|---|---|
  | Broadcast / odd-row fallback | 8.4–15 µs | 2.3–2.9 µs (LL) |
  | All-gather 64–256 KB | 15.9–16.4 µs | 3.1–4.2 µs (LL) |
  | All-gather 1–4 MB (column) | 19.6–38.7 µs | 6.7–15.5 µs (multicast zero-copy) |
  | All-gather 4–16 MB (row) | 34–68 µs | 17–51 µs (multicast zero-copy) |

- LL flags double the bytes: 4 B–16 KB reaches 88–100 % of the lower bound, 256 KB only 55 %. The gap for the column view is one egress-flag round trip, ~3 µs.
- Large all-gather (T × 8192 BF16, 8 GPUs): at T = 32K ring 1,395 < multicast 1,449 < NVLS 1,609 µs; for small sizes multicast is fastest.
- All-reduce (8 GPUs, [8 × rows, 8192]): 1 row one-shot push, 2–8 rows two-shot push, ≥ 9 rows in-place multicast. With push all-reduce each rank receives the other W−1 copies, so 8 GPUs are 1.26–1.61× slower than 4 (per-shape baseline table); thresholds set on 4 GPUs do not transfer to 8.
- The critical path of a communication kernel is "PDL release → local read → one-way NVLink → polling → write-back". Locked-clock stall injection: slope 1.0 after the wait and before the push; 0.5–1.4 µs of slack between push and polling; delaying polling by 1 µs made it 1 µs faster (slope −0.29 at that point).
- Fusing the post-MoE all-reduce into the MoE kernel's tail: MoE rows finish only in the last 4–5 µs, and ≥ 2 NVLink hops are still needed after that; the best version only matched "standalone all-reduce + PDL trigger", and the multicast range was 10–12 µs slower.

## 15. Fragmented NVLink remote writes
- With 8 GPUs pushing to each other, an attention epilogue writing tile fragments directly to remote memory gets only 99–105 GB/s; full-row writes get 361–369 GB/s (67 MB per GPU; with 8K rows, 190 vs 327).
- A locked-clock single-GPU run cannot see this (the kernel slows down, so the required write bandwidth falls below the fragmented-write ceiling); on 8 GPUs at default clocks, short prefill-extend calls take +9 %.
- Staging in smem and then writing full rows removes most of the 8-GPU cost, but ptxas reordered the hot loop (SASS similarity 0.849) and single-GPU got 9 µs slower; none of 120 equivalent formulations preserved the loop. Clue: changing only "where to write" (pointing the pointer at smem) leaves the hot loop unchanged; changing "the shape of the store instruction" changes it.
- Rotating each sender's first destination GPU by rank (so the 8 senders no longer all write to the same GPU first): −8 % per call.

## 16. Compile noise is larger than the gain
- For the same kernel, source changes that do not affect semantics (adding timing, adding a branch that never executes) shift ptxas scheduling by ±5 %. Within one source version, variants compiled separately and run twice differ by ≤ 0.1 %.
- Descriptor precomputation changes measured −0…−3 % in the microbenchmark; variants with the same instruction count that differ only in formulation vary by ±3–6 %, more than the gain.
- The attention hot loop is fragile both ways: adding a larger block of code anywhere in the function (an inline merge outside the loop) costs +2–3 % at every shape with almost identical loop SASS; a `__noinline__` callee with a large stack frame, even behind a warp-uniform condition, pushes uniform values into vector registers (R2UR 8 → 32).
- One MoE kernel has 200–360 B of spill; inside the stage loop it costs 5–12 % per stage. An epilogue change that looked "2–9 % faster" had in fact just removed the spill.
- Practice: compare the hot-loop SASS signature (instruction sequence identical after renaming) on every change; measure effects within 7 % by pairing on the real kernel.

## 17. Misjudging "all large kernels are at the hardware limit"
- A round of 20 read-only reviews concluded unanimously: "no large kernel is badly written; all sit at some hardware limit". The evidence was datasheet bandwidth / power, with 67 % of bandwidth counted as "at the limit"; the prefill MoE "energy lower-bound ratio 0.99–1.01" was computed from the current dataflow, so it was self-referential; "decode DRAM bytes are already 1.00× ideal" was taken to mean time was at the limit.
- Re-reviewed on a different basis (measured same-GPU lower bounds + comparison with public implementations of the same shape), the conclusion flipped: "no large kernel is at the theoretical limit; most are at the limit of this way of writing it":
  - decode MoE: one implementation sits at the zero-compute read stream (~97 %), the kernel under review at 81–88 %;
  - decode GEMV: 1.3–3.2× the lower bound; communication + small kernels: 2.1–4.3×.
- Afterwards BF16 MoE went from 1.16–1.39× to 1.09–1.16× of the measured lower bound (93–94 % of the bound at 4 or more concurrent requests); the W4A16 MoE register-file contention (case 1) was also found by this round's microbenchmarks.
- At the same shape, off-the-shelf libraries are slower than a custom bandwidth-bound kernel (decode shapes: Marlin 2.0–3.5×, FlashInfer / TRT-LLM SM90 CUTLASS mixed-input 1.8–2.1×), and their GEMMs use only 25–37 % of HBM: library speed is not the hardware limit.

## 18. Codegen cliffs: the hot loop changes although you did not touch it
- Prefill MoE kernel: deleting just 263 B of dead code that serving never executes was enough to change the hot-loop SASS: 27 (n256) / 120 (n64) more R2UR per iteration, as ptxas's uniform analysis of the ring slot failed. The timed variant also simplified two loops in `make_plan`: 2K shapes 3.31–3.47 % slower, 5.2K 1.40 % slower, spill 84 / 116 → 124–128 / 144–148. The trigger is not monotonic: making all three changes together returned to the good pattern.
- Sliding-window verify attention: adding one runtime branch made ptxas reorder the whole kernel, 16–32 rows 1.7–2.1 % slower. The fix was compiling two copies with `#define PS 0/1`; PS 0's SASS is byte-identical to the baseline. A template parameter or an inline helper still changes the SASS.
- Prefill attention: adding never-executed counting code to the loop (only for a release counter) slowed the measured global-attention shapes by 0.35–0.45 %; moving the release after the loop removed it.
- Remote-write epilogue changed to stage in smem and then write full rows: none of 120 equivalent formulations preserved the hot loop (similarity 0.849); single-GPU locked-clock 32K 9 µs slower (case 15).
- A pure rename commit: on one baseline 61 / 61 kernels had identical SASS; on another baseline two kernels' scheduling changed.
- Microbenchmark and whole kernel with opposite signs: one W4A16 consumer variant (16-way grouping for small N) was −5…−8 % per stage in the microbenchmark and +5.3…+5.9 % in the whole kernel (769–1,024 rows). Another change (with vs without an epilogue) raised the instructions at the start of each main-loop iteration from 90 to 143 (extra LDL / S2R / MOV), N = 112 19.8 % slower overall.
- Practice: on every change, compare SASS info and the hot-loop signature against the baseline (`tools/`). Only changes with an identical signature may be judged by microbenchmark; if the signature changed, treat it as "scheduling changed" and pair on the whole kernel.

## 19. Fusion vs separate kernels: delayed SM release is also a cost
- Global-layer verify attention: merging combine into the main kernel with a grid sync costs per layer at 1 / 2 / 3 / 4 / 8 / 16 rows +5.5 / +6.1 / +4.5 / +4.3 / +4.1 / +8.1 µs. The cause is not the flags: every SM stays occupied until the last CTA arrives and the merge finishes, so o_proj gets no SMs; when separate, main-kernel CTAs that finish early give up their SMs at ~+21 µs. Adding only the cooperative attribute costs +0.7…1.75 µs per layer (the main kernel must wait for qkv to exit entirely).
- Squeezing attention onto ~24 SMs with qkv running alongside: +5.7…7.7 µs.
- Prefill attention: "last-arriving CTA merges in place" slows only shapes that have splits: sliding-window +2.4…8.6 µs, long global layers +6…+41 µs.
- The formulation kept: combine as its own kernel; only the last block (blockIdx = gridDim − 1) executes `griddepcontrol.wait`, and the other blocks merge via an acquire counter and exit directly.
- Conclusion: PDL chain + separate combine kernel is the Hopper default; before fusing, cost out "delayed SM release" and "flag exchange" (case 10).

## 20. Small-batch verify attention: stuck on the fixed chain, not the tile loop
- Workload: speculative-decoding verify with 8 query tokens per request, 16 query heads and 2 KV heads (64-dim FP8 K and V) per GPU, so each history key costs 128 exp against 256 B of K/V (0.5 exp/B); with exact exp the kernel ran at 2.0–2.5 TB/s.
- Sliding-window verify kernel as a fraction of the read lower bound: 1 / 4 rows 35 / 39 %, 8 rows 30 %, 16 / 24 / 32 rows 36 / 40 / 40 %.
- With the tile-loop compute removed (keeping prologue, fetch and merge; numbers from another report, not re-measured): 8 rows 7.98 / 10.73 µs, 16 rows 10.22 / 12.25, 32 rows 13.32 / 16.44, i.e. 74–83 % of the time is not loop compute. The fixed chain: serial memory accesses sequence lengths → split-KV planning (which KV segments each CTA takes) → page table → K/V.
- Global layers: merge kernel + boundary 3.2 µs (1–4 rows), Q round trip 0.7 µs. This segment shrank only after the four serial accesses sequence lengths → split-KV planning → page table → K/V became two: "record → K/V" (a small PDL kernel writes each CTA's segment table and first page-table entries into a per-CTA record once per step).
- Instruction budget of the main kernel per 64 × 64 head tile: 1,542 warp instructions, 887 cycles, against a read budget of ~486 cycles at 4.45 TB/s (the clock assumed was not recorded; 486 cycles matches 8 KB of FP8 K/V per tile at a 1/132 share of 4.45 TB/s and ~2.0 GHz); floors: MUFU 256, issue ~230, tensor 138. So verify's problem is instruction overhead + MUFU serialized with the gather, not bandwidth; FMA-polynomial exp mainly trades MUFU for issue slots.
- F2FP.SATFINITE.E4M3 packing runs on the ALU pipe, not MUFU.

## 21. PDL carveout: blocks the successor, and carries over to later kernels
- Constructed single-GPU test: predecessor 132 CTAs × 128 threads, trigger at entry, spins 5 µs, no smem; successor needs smem. With default carveout the successor enters at 5.02–5.06 µs (waits for the whole predecessor); with carveout = 100 on the predecessor, 0.42–0.45 µs; if the successor uses no smem, 0.45 µs either way. Only the case "predecessor uses no smem at all" was tested.
- Setting carveout on the push all-reduce kernel in serving: throughput change at 4 / 16 / 32 concurrent requests −0.07 / −0.08 / −0.20 %, each indistinguishable from 0; the earlier "L1 side effect" explanation was withdrawn.
- Carry-over: carveout = 100 on a prefill post-processing kernel made that kernel itself 4 → 10 µs and the prefill attention after it 80 µs slower (the small L1 share carries over to later kernels). In case 6, maximum carveout on a small side kernel lost more throughput than default carveout at every concurrency level.
- Inventory of ~210 handoffs in one decode step at 4 concurrent requests: almost none are blocked only by smem; most are blocked by registers (MoE kernel 64,512 / 65,536, attention 65,536), or the handoff does not use PDL at all (stream join, no trigger, small torch kernels).
- Conclusion: change carveout only when the successor really is blocked by smem, then confirm with a paired engine A/B; never set it globally.

## 22. Price list of cross-GPU sync primitives
- 8×H200 ping-pong measurements: write-acknowledge round trip 0.93–0.96 µs; sys fence 0.60; release-red / acquire one way 1.24; empty graph node 0.8–1.0; flag-sync lower bound 0.94 + 0.64 ≈ 1.58 (sum of two measured terms); flag carried in the data ~0.64.
- The torch symmetric-memory barrier costs 2.95 µs more than no sync, and 3.4–4.9 µs per call on the critical path in serving; a custom two-phase (sense-reversing) barrier with PDL on both sides costs 1.46 µs more than no sync.
- Folding the signal into the producer's tail was 0.1–7.9 µs slower than even the torch barrier; putting arrive + wait in the consumer's prologue was 2.9–8.7 µs slower.
- sys-scope release: 1.8 µs when idle; 5.7 µs with 64 CTAs × 32 KiB of unicast in flight; 20 µs with multicast in flight (33 µs at 128 CTAs).
- Dependency edges: copy-engine copy → GEMM in-graph event edge 5–7 µs (a 1-thread kernel that waits for the copy and then releases the GEMM: 2.1 µs); dependency on reading peer data 5–6.5 µs (local 1–2); `cuStreamWriteValue32` with a fence 17.9 µs.
- Conclusion: carry the flag in the data whenever possible instead of a separate flag; order work with a small PDL kernel instead of event edges and stream memory operations.

## 23. Memory model: errors that pass every test
- `fence.proxy.alias`: a deliberately constructed "multicast write, then immediate unicast read with no wait", 12 configurations × 8 ranks, gave 31,482,406 wrong vectors in total without the fence; 0 errors under production-style polling. 0 errors does not mean the protocol is correct.
- One warp acting as "releaser" for another (`fence.acq_rel.gpu` + relaxed red) while the writer is a different warp: wrong results (single GPU, across CTAs; the original record does not state whether the writer and the releasing warp were synchronized). Under the PTX memory model, a release covers only this thread's writes and writes ordered before it through synchronization. Practice: the writer releases after its own stores (`red.release` or a fence), or does `bar.sync` first and then one thread releases. A release stalls that warp for 2–3 µs; overlap it across several writer warps.
- `cp.async.bulk.shared::cluster.shared::cta` with the own CTA as destination (cluster size 1): plain runs show 0 errors. The PTX ISA requires the destination to be a different CTA of the cluster.
- Shared-to-shared bulk copy with `mbarrier::complete_tx`: reading the code against the spec showed it is not tracked by bulk async-groups (`commit_group` / `wait_group.read`), so the original bulk-group wait before exit was a no-op; replaced with a split cluster barrier before exit. Before vs after the fix: 352 / 352 bitwise-identical in direct comparison, and all metrics identical on another 1,567 cases; no test ever reproduced the original problem. This one was found only by reading the spec.
- `fence.proxy.async` is per thread: the lanes that skipped it never showed a symptom; changed per spec so the whole warp fences.
- LL protocol: originally the flag and data shared one 16 B vector store; changed to 64-bit (data, tag) pairs.

## 24. Stand-ins in unit tests miss concurrent interference
- For M > 128 the router GEMV uses 128 CTAs; running alongside the 132-CTA all-gather, the all-gather gets +72…260 µs per step (net +65…+330 µs at 21–30 rows). Tested separately in unit tests, router and all-gather both looked normal.
- The speculative-decoding draft model's SS wgmma GEMM is 7–12 % slower with TMA fills beside it (starting already at 27 B/clk); with ld.global beside it, no slowdown.
- TMA boxes partly out of bounds: 24 / 32 / 56 rows out of bounds 44.7 / 49.1 / 56.1 µs vs 44.3–44.9 µs in bounds; it slows down only when many rows are out of bounds.
- Split-K with an L2 reduction that spins across CTAs requires the whole grid to be co-resident; co-resident with other kernels in serving it could deadlock in theory (not observed).
- Communication overlap: with `torch.topk` as the router stand-in, the router branch got longer and the overlap gain measured ≈ 0; with the real kernel, −0.85…−2.5 µs per call.

## 25. The real cost of a cross-GPU all-gather copy
- A peer-to-peer copy (nsys copyKind 10) issued by the all-gather of a sequence-parallel prefill path (the qkv input of long first turns) took 3.2 % of wall clock at 32 concurrent requests.
- SGLang's HiCache write-through is `[memcpy DtoH]`: its own side stream, pinned memory, 1.42 s per GPU at 32 concurrent requests, 85 % overlapped with compute, not on the critical path.
- The real cost is not the copy itself: ~7 µs per dependency edge (in-graph event edge 5–7 µs); barrier before the all-gather ~23 µs (25–29 µs per 4096-row layer); 4.5–8 % contention with the concurrent GEMM (in a single-GPU test at the power limit, the clock drops 4.5 % at the same power; the rest is bandwidth).
- Making the copy itself faster made the GEMM 21–29 % slower. Letting a 1-thread kernel wait for the copy before releasing the GEMM saved 27.8 µs per 4096-row all-gather layer, but one paired engine run showed no gain (noise level); not merged.
- Lesson: judge a copy's cost by its dependency edges and contention, not by its own duration.

## 26. Dynamic clock jitter: who an 8-GPU barrier waits for
- At the power limit each GPU's clock has sd 2–3.5 %, correlation time 10–20 ms, independent across GPUs. Every 8-GPU all-reduce / barrier waits for whichever GPU is slowest at that moment.
- Synthetic probe (8 GPUs run the same GEMM bursts, a 1-element all-reduce every ~13 ms): barrier wait 4.4–5.5 % (3 machines, including one in-engine validation); 4-GPU locked-clock control 1.2–1.3 % (fixed overhead). Even the machine with the smallest GPU-to-GPU differences shows 4.4 %, so it is mainly dynamic jitter, not one GPU being consistently slow.
- Cross-GPU barrier wait in real prefill steps of long first turns is about 5.9 % (43 ms / 730 ms; estimated, not directly measured), the same order as the probe.
- The other side: in decode at 16 / 32 concurrent requests at the power limit, the static clock spread across GPUs is 5.5 % (hot GPUs at 74–78 °C clock 3.5–6 % lower than those at 60 °C at the same 690 W) and the lowest-clocked GPU arrives last most often, but it explains only an estimated 12–24 % of the wait.
- Corollary: gains from balancing and wait removal vary with jitter; a static "pick out the slow GPU" approach has a very small ceiling. Engine-level consequences → `engine-design` §1.

## 27. Microbenchmark conditions differ from the serving load
- Clock: in serving at 16 / 32 concurrent requests, heavy kernels run at 1,360–1,660 MHz (69–84 % of max clock). Single-GPU microbenchmarks at low duty cycle or with light kernels run near 1,980 (not measured directly), while microbenchmarks replaying heavy kernels continuously also hit the power limit (~690 W, 1.55–1.65 GHz). So either load all 8 GPUs at once or add background load to push the clock to 1,450–1,550, and report the clock with every µs.
- Data: a diagnostic variant of a prefill MoE fed the MMA zeros or raw undecoded bits; whole-kernel energy −40 %, clock 1.55 → 1.88 GHz, misread as "this compute can be saved". A clean microbenchmark: all-zero operands cut energy per wgmma by 57–59 % (locked at 1,410 MHz); all-zero data 316 W / 1,771 MHz vs normal 680–690 W / 1,600–1,680 MHz; ones 520–560 W vs random ~699 W.
- Routing: synthetic routing (each token sampled independently, heavy-tailed expert popularity) gives hot experts 100+ tokens, cut into compute-bound 64-token tiles, adding ~18 µs at 256 tokens per call; real recorded routing has no such segment. Use routing recorded in serving, taking the forward pass whose active-expert count is the median.
- GPU count: push all-reduce is faster on 4 GPUs than on 8 (each rank receives the other W−1 copies); accept threshold conclusions only at the target GPU count.
- `nvidia-smi -lgc 1500` really gives 1,500 MHz for light kernels (communication kernels ≤ 205 W) but only 1,380–1,395 MHz for heavy GEMMs. Verify with telemetry after locking the clock.

## 28. setmaxnreg budgets and launch bounds
- A persistent BF16 GEMM with one producer WG and two consumer WGs (384 threads; setmaxnreg 56 / 224) branched on `if (threadIdx.x < 128)`. That condition is warpgroup-aligned, but ptxas could not prove it warp-uniform, so it compiled the consumer code at the launch limit (384 threads → 168 registers); `setmaxnreg.inc 224` had no effect and a 64-register accumulator pack spilled 256 B.
- Branching on `wg = __shfl_sync(~0u, threadIdx.x >> 7, 0)` instead (the CUTLASS / FA3 idiom) made the same code spill 0 B, with the consumers at 224 registers, above the 168-register launch limit.
- With a role branch ptxas cannot prove warp-uniform (`threadIdx.x >> 7` without the broadcast), ptxas 13.0 refused any code region above the launch-bounds register limit, setmaxnreg included: a small test reported C7602 in all 4 placements tried. Example: with 16 warps per CTA the limit is 128 registers, while an m64n216 wgmma needs at least 134.
- PTX rules that bite here: all warps of the warpgroup must execute the same setmaxnreg, and they must synchronize explicitly between consecutive setmaxnreg; `.inc` blocks until the CTA register pool has enough registers, so it waits forever if total demand exceeds what the launch allocated.
- Check: `-Xptxas -v` (or NVRTC `--ptxas-options=-v`) for spills and register counts after any change to role branches.

## 29. PDL ordering is transitive through the predecessor's wait
- A fused norm kernel read, before its own `griddepcontrol.wait`, a residual and convolution coefficients written two or more kernels earlier. Its immediate predecessor was an all-reduce whose every variant (one-shot / two-shot push, two-shot pull, a memcpy before pull) executes `griddepcontrol.wait` before `launch_dependents`.
- So when the norm kernel starts, the all-reduce has passed its wait, which means the kernel before it has completed, and so on backwards: everything written two or more kernels back is complete and visible. Only the immediate predecessor's own outputs must be read after the wait.
- Evidence: 2,128 CUDA-graph replays on 8 GPUs were bitwise identical, consistent with the reasoning. The argument rests on completion order; the PTX ISA itself states visibility of prerequisite grids' memory operations only to the grid that executes `griddepcontrol.wait`.
- Fragility: a single predecessor variant that triggers at entry (before its own wait) silently breaks the chain, and a scan of the successor alone cannot see it. Re-check every predecessor variant when changing where it triggers.

## 30. Memory-bound floors scale with the SM clock below ~1.5 GHz
- The floor of a residual / norm kernel was defined as a torch copy of the same bytes (M = 4096). It took 98 / 99 / 125 µs at 1,830 / 1,500 / 1,200 MHz: flat above ~1.5 GHz, then slower with the SM clock (~2.7–2.8 KB per clock), probably because L2 and the crossbar run in the same clock domain as the SMs (proposed to explain these three timings, not established).
- During long prefills the GEMMs held the GPU at ~1.45 GHz, so the kernels between them run near the knee.
- Practice: measure floors at the clock the kernel really runs at (SKILL.md §1.3, §3), and state that clock with the floor.

## 31. Dense BF16 GEMM at the power limit: the ladder from compute-only to cuBLAS
- Question: how far is cuBLAS from the limit on prefill-size dense GEMMs, and can a hand-written GEMM beat it? One GPU pinned at 700 W, real weights, variants alternated on the same GPU, medians, TF/s:

  | Shape | Pure wgmma | + barrier | + L2 → smem (one operand multicast) | + HBM reads | + output write | cuBLAS |
  |---|---:|---:|---:|---:|---:|---:|
  | 4096 × 8192 × 8192 | 828.5 | 824.8 | 729.9 | 700.4 | 687.0 | 689.1 |
  | 4096 × 8192 × 4096 | 827.4 | 823.3 | 724.4 | 695.4 | 668.7 | 672.6 |
  | 32768 × 2304 × 8192 | 829.1 | 824.6 | 725.2 | 691.9 | 677.6 | 684.3 |

- cuBLAS is 1.20× the compute-only bound: barrier 0.4 %, L2 → smem 11.5 %, HBM 4 %, output write and tail 2 %. The first two cannot be avoided on Hopper: the registers hold one 128 × 256 accumulator tile, and only clusters of 2 fill all 132 SMs, so only one operand can be shared by multicast. With minimum HBM reads and the tail fully hidden the reachable rate is ~715 TF/s (estimated): cuBLAS ≈ 1.04×, a hand-written persistent GEMM ≈ 1.03× (bitwise equal to cuBLAS, within ±1 % of it).
- The earlier bound "FLOP × ~1.0 pJ/FLOP ÷ 700 W" is 700 W ÷ cuBLAS's own rate, so cuBLAS always scores ~1.00 against it. Marginal coefficients back-solved from the ladder (estimated, ±15 %): tensor + smem read 0.845 pJ/FLOP, L2 read ~3.9 pJ/B, smem write ~6.8 pJ/B, HBM read ~37 pJ/B.
- Small blocks (512–2,368 rows per GPU, 8 blocks in one launch of the hand-written GEMM): 67–81 % of the compute-only bound. The extra loss is the large-shape 1.215× ÷ full-wave rate ÷ row utilization (at 704 rows the last tile of each block is half empty), residual ±0.4 % at ≥ 896 rows. It was still 2–11 % faster than 8 cuBLAS calls.
- Measured and ruled out on the real kernel (throughput change): RS main loop −15 %; stream-K tail −6…−25 %; full stream-K at small M −13…−28 %; staggering the two consumer WGs ±0; 2 × 2 clusters −7 %; 128 × 128 tiles for small blocks 3–14 % slower; L2 hints −1…−6 % or no change. Tuning stopped there: below 90 % of the bound, but with the whole gap attributed and the alternatives for each piece ruled out (`kernel-profiling` §8).
