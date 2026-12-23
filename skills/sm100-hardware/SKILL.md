---
name: sm100-hardware
description: >-
  Limits, hardware contracts, instruction notes and data layouts for CUDA kernels on NVIDIA Blackwell datacenter GPUs
  (compute capability 10.x: B200 / GB200 on sm_100a, B300 / GB300 on sm_103a). Use when writing, reviewing or tuning
  such a kernel with TMA and mbarriers, tcgen05 MMA and tensor memory (TMEM), shared-memory operand descriptors and
  swizzles, accumulator and epilogue layouts, named barriers and warp roles, clusters or DSMEM, PDL, cross-CTA flags or
  grid-wide waits, or state kept across calls; and before claiming a kernel is at the hardware limit.
---

# Blackwell (sm_100 family) kernels: limits, contracts, instruction notes, layouts

Check which GPU you are on (`nvidia-smi --query-gpu=name,compute_cap --format=csv`): §0 lists what differs between
the chips; §1 gives GB300's limits. Measurements and their conditions: `reference/measured.md`; contract evidence:
`cases.md`; probes: `scripts/`.

## 0. The chips

| | B200 / GB200 | B300 (HGX) | GB300 |
|---|---|---|---|
| Build target | `sm_100a` (CC 10.0) | `sm_103a` (CC 10.3) | `sm_103a` (CC 10.3) |
| SMs | 148 (some GB200 parts report 152) | 148 (160 on the full die) | 152 |
| Power limit | 1,000 W (HGX B200), 1,200 W (GB200) | 1,100 W | 1,400 W |
| HBM | 180 GB at 7.7 TB/s (B200), 186 GB at 8 TB/s (GB200) | 270 GB, 7.7 TB/s | 279 GB, 8 TB/s |
| Dense FP4 per GPU | 9–10 PFLOPS (K = 64 only) | 14 PFLOPS (K = 96) | 15 PFLOPS (K = 96) |
| Dense FP8 / BF16 per GPU | 4.5–5 / 2.25–2.5 PFLOPS | 4.5 / 2.25 PFLOPS | 5 / 2.5 PFLOPS |
| FP64 | 37–40 TFLOPS on the FP64 tensor cores | 1.2 TFLOPS, tensor cores included | 1.3 TFLOPS, tensor cores included |
| INT8 tensor cores, dense | `kind::i8`, 4.5–5 POPS | 153.5 TOPS: no tcgen05 `kind::i8` (it does not assemble), warp `mma.sync` only | 165 TOPS, as B300 |
| Special functions (exp2) | 5 TeraExp/s | 10.7 TeraExp/s (full chip): twice sm_100's rate per SM per clock | as B300 |

The same on both: shared memory (228 KB per SM, 227 KB per CTA), TMEM (256 KB per SM), clusters, the tensor-core rate
per SM per clock of every kind they share (§3), and the contracts (§2). Query the SM count of your part.

## 1. GB300 limits

| Quantity | GB300 |
|---|---|
| Resources | 152 SMs; shared memory 232,448 B per CTA (static included, padded to 1 KB; beyond 48 KiB only dynamic, with `cudaFuncAttributeMaxDynamicSharedMemorySize`); L2 135,528,448 B |
| SM clock | 2,070 MHz max; base 1,260. Under full tensor load the clock settles at 1,450–1,920 MHz by kind and data (1,400 W power cap); a base lock holds 1,255–1,260 at up to 1,116 W. A short streaming kernel with tcgen05.mma or mma.sync in its loop ran at 1,960–1,962 |
| Power | 1,400 W limit; memory-bound kernels stay at 2,070 MHz at 1,160–1,330 W |
| HBM | Reads 7.4–7.5 TB/s by 1-D bulk TMA (copies of ≥ 16 KB, 96–128 KB in flight per SM, ≥ 2 GiB; 512 MiB 7.3, 128 MiB 6.7–6.8, 32 MiB 5.0–5.1), the same base-locked from 2 GiB at 128 KB in flight; LDG 6.8; write-only 7.44–7.62 |
| L2-resident | 64 MiB re-read 6.17 µs (~10.9 TB/s) |
| Parallelism | 96–128 KB in flight per SM saturates HBM (TMA copy sizes: §3). LDG (16-B `__ldcs`) launch shapes per SM: 1 × 1,024 threads 4.8–4.9 TB/s, 2 × 1,024 6.4–6.8, 8 × 512 6.8 (ranges over runs and probes: `reference/measured.md` §3) |
| Shared memory | 128 B per clock per SM for tensor-core operand reads (117–120 with `cta_group::2`) |
| Launch | Empty one-node graph 0.86–1.12 µs (CUPTI span), 0.83–0.86 µs per node back to back |
| Latency | Cold DRAM load p50 978 cycles, each further dependent one ~1,000–1,100 cycles (0.48–0.54 µs; 48 or 152 CTAs × 128 threads); L2 hit 294–375 cycles |
| mma.sync | m16n8k16 BF16 605 TFLOPS, latency 20.4 cycles |
| CUDA cores | FFMA 113.6–117 lane operations per clock per SM (≈ 3.6 warp instructions; 71.5–72.0 TFLOPS); MUFU.EX2 31.96 lane operations (≈ 1 warp instruction) |
| Beside full-rate tcgen05 | MUFU.EX2 ×1.085, int4→bf16 dequant ×1.046, tcgen05.ld ×1.079, MMA ×1.000–1.023; FFMA: §3 |
| Across CTAs | GPU-scope atomic chain relaxed 841, acq_rel 1,580 cycles; cluster rendezvous 457–520 (sizes 2–16) |

tcgen05 dense, 152 SMs, N = 256, TFLOPS at the free clock (power-capped) / base-locked (cost per MMA: §3):

| TF32 | BF16 | FP8 | FP4 K = 64 | FP4 K = 96 (`cta_group::2`) |
|---|---|---|---|---|
| 1,152–1,166 / 782 | 2,170–2,253 / 1,564 | 3,841–4,132 / 3,128 | 8,081–8,859 / 6,257 | 10,802–11,659 / 9,364–9,384 |

Other chips differ in SMs, clocks and power: rerun `scripts/` there (outputs in `scripts/recorded/`).
`scripts/lock.sh base <program>` holds the clock for the program's whole process (ncu 2026.3.1).

## 2. Hardware contracts

These hold on every chip in §0.

1. **Barrier lifecycle.** One thread initializes (`init(&bar, n)` on a `cuda::barrier`, or
   `cuda::ptx::mbarrier_init`), adds `cuda::ptx::fence_mbarrier_init(sem_release, scope_cluster)` if the async proxy or
   another CTA uses it; a CTA-wide (cluster-wide) barrier then precedes any arrive, wait, byte arming or copy, in any
   warp. Each phase gets exactly its arrivals and bytes (TMA counts out-of-bounds fill) and each wait its parity; all
   users finish before reuse; storage repurposed for data is first invalidated by one thread (`mbarrier.inval`, or
   destroy the `cuda::barrier`), then a barrier (case 1).
2. **Launch dependency (PDL).** In a PDL-launched kernel, every thread calls `cudaGridDependencySynchronize()` before
   reading the predecessor's output, prefetches included, unless that data was published separately for early use.
   Polling a flag does not replace this call (case 2).
3. **Grid-wide progress.** Every producer a wait depends on must be able to run. A whole-grid barrier needs all CTAs
   resident: launch cooperatively (`cudaLaunchCooperativeKernel` or `cudaLaunchAttributeCooperative`;
   `cg::this_grid().sync()`). The launch fails with error 720 if the grid cannot fit, and the barrier covers only its
   own grid. Waits only on lower tickets (taken from an atomic counter at CTA start, the first ticket publishing without
   waiting) need no co-residency; cluster peers are co-scheduled (case 3).
4. **Cluster shared memory.** A push into a peer (`st.async`, or a bulk copy completing on the receiver's mbarrier)
   is complete when the receiver's wait on that mbarrier returns (`cp.async.bulk.wait_group.read` covers only committed
   bulk groups); ordinary remote stores are published by a release arrive and an acquire wait. A final cluster
   rendezvous after the last remote access, reads included, precedes buffer reuse and any CTA's exit (case 4).
5. **Tensor memory.** Every `tcgen05.alloc` is freed by `tcgen05.dealloc` on every exit path, early returns included
   (`cta_group::2`: in both CTAs); relinquish the allocation permit once the CTA allocates no more.
6. **Async-proxy fences.** A fence orders only its own thread's accesses (generic vs async proxy) and completes no
   copy. Each writer of shared memory a TMA store reads fences (`cuda::ptx::fence_proxy_async(space_shared)`) before the
   barrier handing it to the issuer; each reader of a TMA-filled slot fences before releasing it; an issuer bulk-reading
   global data another CTA wrote fences after its acquire (case 6).
7. **Tensor-core completion.** Read accumulators and reuse operand buffers only after waiting on the mbarrier the
   issuer's `tcgen05.commit` arrives on (paired MMA: multicast the commit to both CTAs' barriers, or the owner waits and
   syncs its peer), then `tcgen05.fence::after_thread_sync`; `tcgen05.wait::ld` before using loaded registers. Before an
   accumulator is overwritten or freed, every warp reading it has finished `tcgen05.wait::ld` and signalled through a
   fenced handoff.
8. **State across calls.** Counters, flags and workspaces that outlive a launch are reset by every call on every
   path, or carry a generation; set them up before graph capture; overlapping calls do not share them. Tensor maps hold
   raw pointers: keep the tensors alive (case 8).
9. **Cross-CTA flags.** Publish with a release store or RMW on `cuda::atomic_ref<T, cuda::thread_scope_device>`; poll
   with relaxed atomic loads, then acquire once after the flip (an acquire per spin invalidates L1). Writers synchronize
   before one lane releases, readers after one lane acquires; a TMA-written payload needs the issuer's
   `cp.async.bulk.wait_group 0` first. Do not poll with plain or `.cg` loads (case 9).

## 3. Instruction notes (CUDA C++ first)

- **TMA.** 1-D load: `cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(bytes), bar)` on a `cuda::barrier`, issued
  by one thread per tile, counts its own bytes: participants only arrive and wait. Both addresses and the size must be
  multiples of 16 (otherwise the result is undefined; copy unaligned tails byte by byte). Raw
  `cuda::ptx::cp_async_bulk` / `cp_async_bulk_tensor` loads (map from `cuTensorMapEncodeTiled`) complete on an mbarrier
  armed once per phase with `mbarrier_arrive_expect_tx` for the full bytes; consumers loop on
  `mbarrier_try_wait_parity` (it may return false) and flip the slot's parity each lap. A store (shared → global)
  completes through the issuing thread's bulk group: that thread commits and waits with
  `cp.async.bulk.wait_group.read 0` before the source is reused. With one barrier phase per copy, the issuing thread
  spends ~160–230 SM cycles per copy, which limits the bandwidth of copies under 4–8 KB (1 KB copies from one issuer
  per SM: 1.4–2.0 TB/s). Arm one phase for several copies (8 × 2 KB per 16-KB stage read 5.3–6.2 TB/s
  by grid, against 6.1–6.3 for that probe's 16 KB copies), move ≥ 16 KB per stage with 96–128 KB in flight per SM, or
  issue from several CTAs per SM.
- **tcgen05** (`cuda::ptx::tcgen05_*` where your library builds them for the target, else PTX; working helpers:
  `scripts/micro.cuh`). TMEM is 128 lanes × 512 columns of 32 bits per SM. One warp allocates (power-of-two columns,
  32–512), writing the address to shared memory (`cta_group::2`: the same warp in each CTA allocates and frees, with
  equal columns and shared-memory offset; one CTA issues); then `tcgen05.fence::before_thread_sync`, a CTA (pair:
  cluster) barrier, `tcgen05.fence::after_thread_sync`. A in TMEM is written with `tcgen05.st` + `tcgen05.wait::st`,
  then the same fence–barrier–fence. The first MMA into a fresh tile passes accumulate = 0. Issue from one lane of a
  converged warp chosen by elect.sync (`cg::invoke_one` on a 32-thread tile emits it): under `if (threadIdx.x == 0)`
  ptxas wraps each MMA in its own ELECT loop, ~54 issue cycles each. Precompute descriptors (108 vs 45 cycles per MMA
  with the math in the loop) and commit once per stage. `tcgen05.ld` is warp-collective; warp w reaches only TMEM
  lanes 32·(w % 4) to 32·(w % 4) + 31.
- **MMA cost, every kind** (M = 128 per CTA; `reference/measured.md` §7, `scripts/mma_cost_lowbit.cu`). Cycles per MMA =
  max(N/2, shared-memory operand bytes per SM ÷ 128 B/clk (117–120 with `cta_group::2`), ~19–24 cycles to issue).
  Math-bound, every kind does 256·K MAC per clock per SM:

  | Kind | K | Shared-memory bytes per row per MMA | vs BF16 | Chips |
  |---|---|---|---|---|
  | tf32 | 8 | 32 | 0.5× | all |
  | f16 (BF16, FP16) | 16 | 32 | 1× | all |
  | f8f6f4 (FP8; FP6 / FP4 padded to 32 B per row, so FP8 speed), mxf8f6f4 | 32 | 32 | 2× | all |
  | i8 | 32 | 32 | 2× | sm_100a only |
  | mxf4, mxf4nvf4 (block32, or NVFP4 block16) | 64 | 32 | 4× | all |
  | the same with K = 96 (instruction descriptor bit 31) | 96 | 48 | 6× | sm_103a only |

  Cycles per MMA by N (BF16; K ≤ 64 kinds the same from N = 64; with A in TMEM at N = 32, 18–24 by kind and issue
  loop):

  | N | 32 | 64 | 128 | 256 |
  |---|---|---|---|---|
  | A in shared memory | 40 | 48 | 64 | 128 |
  | A in TMEM | 18.6–22 | 32 | 64 | 128 |
  | `cta_group::2`, A in shared memory | 39 | 43 | 64 | 128 |

  For small N put A in TMEM: every kind accepts it, block-scaled and K = 96 included (CUTLASS ships only
  shared-memory-A atoms for those). K = 96 with A in shared memory on `cta_group::1` is bound by its 48 B rows at every
  N (144 cycles at N = 256); its full rate needs `cta_group::2` at N = 256 or A in TMEM at N ≥ 64.

  Scale factors: each 512-B `tcgen05.cp` costs 8 shared-memory cycles. At N = 256 the copies cost nothing for
  mxf8f6f4 and K = 64 block32, and up to +25 % for block16 K = 96 with A in shared memory on `cta_group::1` (+12 %
  even with A in TMEM); `reference/measured.md` §7b has every placement.

  From issue to the commit's mbarrier phase completing: c + N/2 cycles (c = 136–146 for f16, tf32, f8f6f4, by issue
  loop; 151–153 block-scaled K ≤ 64; 169–173 K = 96), 30–50 less with A in TMEM, 30–35 more with `cta_group::2`.
- **Warp placement.** Keep FFMA-heavy warps off the MMA warp's sub-partition (`warp_id % 4`), where FFMA competes with
  MMA issue. At N = 256: ×1.06–1.11 with 1 or 2 FFMA-saturating warps there, ×1.98 with the FMA pipe saturated on
  every sub-partition, ×1.00 with FFMA warps only elsewhere. An issue-bound MMA (N = 64, A in TMEM) slowed ×1.71 with
  two FFMA warps per sub-partition.
- **Exponentials.** MUFU.EX2 does 32 lanes per SM per clock on sm_103a and half that on sm_100a (§0). A softmax bound
  by MUFU can compute part of its exponentials with an FMA polynomial; this helps more on sm_100a.
- **Named barriers vs mbarriers.** For warp-to-warp handoff inside a CTA without async-proxy completion, prefer named
  barriers: producers `bar.arrive id, n` (inline PTX), consumers `__barrier_sync_count(id, n)`, n = threads of both
  sides, IDs 1–15 (0 is `__syncthreads()`); a reused slot needs a return signal on a second ID. A handoff took 94–106
  cycles, an mbarrier arrive + try_wait 137–162. Use mbarriers for async-proxy completion and between CTAs of a cluster.
- **PDL.** Launch the dependent with `cudaLaunchAttributeProgrammaticStreamSerialization`. It may start once every
  predecessor CTA has called `cudaTriggerProgrammaticLaunchCompletion()` or exited, or only after the predecessor
  ends, so the predecessor must never wait for it. The trigger makes no data visible (contract 2).
- **Clusters and DSMEM.** `__cluster_dims__` or `cudaLaunchAttributeClusterDimension` (above 8 needs
  `cudaFuncAttributeNonPortableClusterSizeAllowed`; 16 is the most); size grids with `cudaOccupancyMaxActiveClusters`;
  `cg::this_cluster().map_shared_rank(ptr, rank)` gives a peer's address. A relaxed arrive at entry
  (`cuda::ptx::barrier_cluster_arrive(sem_relaxed)`) with `barrier_cluster_wait()` before the first remote access
  ensures the peers are running; it makes no data visible (contract 4).

## 4. Layouts

Measured on GB300 with `scripts/layout_probe.cu` and `scripts/tma_sweep.cu` (`reference/measured.md` §11); every
layout below was checked element by element.

- **MMA operands in shared memory.** All eight canonical layouts cost the same (BF16, M = 128: 48 / 64 / 128 cycles
  per MMA at N = 64 / 128 / 256): K-major or MN-major, with no swizzle or a 32B, 64B or 128B swizzle. Pick the one your
  producer writes best (TMA box, transposed source, reused epilogue buffer). Descriptor: start / 16 (bits 0-13),
  LBO / 16 (16-29), SBO / 16 (32-45), 1 at bit 46, layout type at bits 61-63 (0 none, 6 32B, 4 64B, 2 128B);
  instruction-descriptor bits 15 and 16 make A and B MN-major. A W-byte swizzle XORs offset bits [4, 4 + s) with
  [7, 7 + s) (s = 1, 2, 3) from a 1,024-B aligned base. Strides that gave correct results:

  | Layout | Atom | LBO | SBO | Next 16 K values (BF16) |
  |---|---|---|---|---|
  | K-major, no swizzle | 8 rows × 16 B | next atom along K | next 8 rows | start + 2 LBO |
  | K-major, W-byte swizzle | 8 rows × W B | unused (16) | next 8 rows (8 W) | start + 32 B in the row, then the next K region |
  | MN-major, no swizzle | 8 K × 16 B (8 M or N values) | next atom along K | next 8 M or N values | start + 2 LBO |
  | MN-major, W-byte swizzle | 8 K × W B (W / 2 values) | next W / 2 M or N values | next 8 K (8 W) | start + 2 SBO |

- **TMA box width.** 8 KB tiles from 8,192-B source rows, L2 promotion 256 B, TB/s:

  | Box row width | 128 B | 64 B | 32 B |
  |---|---|---|---|
  | TMA alone, tiles interleaved across CTAs | 7.2–7.4 | 6.4 | 4.8–4.9 |
  | TMA alone, one contiguous run per CTA | 7.3 | 6.8–6.9 | 6.4 |
  | TMA alone, base-locked | 7.1–7.3 | 7.1–7.3 | 6.0–6.1 |
  | With a consumer reading each tile | 6.7–6.9 | 6.7–6.9 | 6.7–6.9 |

  With the box width equal to the swizzle span, the swizzle mode changed bandwidth by less than 3 %. Prefer 128-B rows
  when TMA alone sets the rate.
- **Accumulator in tensor memory** (dense `kind::f16` MMAs, F32, one column per element):
  - M = 128, `cta_group::1`: row m in lane m, element n in column n.
  - M = 64, `cta_group::1`: 16 lanes of each 32-lane group: with D at lane 0, rows 16q .. 16q + 15 in lanes
    32q .. 32q + 15; with D at lane 16, in lanes 32q + 16 .. 32q + 31. The other 16 lanes are not written.
  - M = 256, `cta_group::2`: each CTA holds its 128 rows in lanes 0-127.
  - M = 128, `cta_group::2`: each CTA holds 64 rows: lanes 0-63 the first N/2 columns, lanes 64-127 the rest, both in
    columns 0 .. N/2 - 1 (N = 64, 128, 256 tested).
- **Reading it** with `tcgen05.ld`: thread t's register i holds the element at the row and column below, relative to the
  addressed lane and column. Rates are for 4 warps reading 128 × 256 F32 with 64-register loads, each waited:

  | Shape | Row | Column | B per clock per SM |
  |---|---|---|---|
  | `32x32b` | t | i | 315 |
  | `16x64b` | t/4 + 8 (t % 2) | 2i + (t/2) % 2 | 203 |
  | `16x128b` | t/4 + 8 (i % 2) | t % 4 + 4 (i/2) | 187 |
  | `16x256b` (the `mma.sync` accumulator fragment) | t/4 + 8 ((i/2) % 2) | 2 (t % 4) + i % 2 + 8 (i/4) | 134 |
  | `16x32bx2`, split offset 64 | t % 16 | i + 64 (t/16) | 176 |

- **Epilogue staging in shared memory.** From `32x32b` registers (a row per thread), 16-B stores of a row-major tile
  with 512-B rows take 6.3× longer to issue (86 vs 14 cycles per store per warp) and 6.8× longer to complete than with
  528-B rows or a 128B-swizzled layout (16-B chunk XOR row % 8 in 128-B rows). A TMA store with SWIZZLE_128B and
  128-B boxes takes the swizzled layout; SWIZZLE_NONE with a 512-B box takes the row-major one.
- **Low-bit operands** (`scripts/mma_cost_lowbit.cu`, `reference/measured.md` §7b). `kind::f8f6f4` pads FP6 and FP4
  to 32 B per row per MMA (per 16 values: FP6 12 B + 4 B, FP4 8 B + 8 B), so they take FP8's cycles per MMA;
  `mxf4` / `mxf4nvf4` take FP4 packed two per byte. With A in TMEM, f8f6f4's FP4 is one value per byte in bits 5:2.
  Scale factors reach TMEM by `tcgen05.cp.32x128b.warpx4` from 512 contiguous bytes (32 rows × 16 B, no swizzle;
  copied to all four lane groups). K = 96 steps (48 B per row, sm_103a) cross 128-B swizzle rows: the tested layout
  sets descriptor bit 52 and puts the address of the buffer that continues K in LBO.

## 5. Pitfalls

- **ptxas moves loads** below the first `__syncthreads()` or past a reduction, even inside `asm volatile`. A
  dependency on a runtime zero, or a minimum-CTAs-per-SM launch bound, kept them in place; check the SASS.
- **64-bit integer division** and modulo by a general runtime divisor compile to a called subroutine (`CALL` in the
  SASS): two ahead of the first load cost +0.35–0.59 µs, and one per copy slowed a TMA issue loop 2.4×. A 32-bit
  divide-and-modulo by a runtime value per copy still cost ~120 cycles per copy (1 KB tensor copies 0.96 vs 1.48 TB/s).
  In issue loops, advance counters instead of dividing.
- **Code generation**: a conditional store became a branch (+5–7 %); runtime-indexed register arrays spill to local
  memory; every live lane a warp-collective's mask names must execute the same call with the same mask, and a
  shuffle's source lane must take part (case 10: a violation hung).
- **Waves and residency**: size grids from the queried SM count (§0): one CTA past a wave cost +4.5 % (152 → 153),
  +18 % (608 → 609). Shared memory comes out of L1: ≥ 100 KB per CTA cut an LDG stream from 5.80 to 4.37 TB/s (≤ 96 KB
  did not), while a TMA ring of ≥ 16 KB bulk copies with 128–192 KB of slots still read 7.0–7.5.
- **Launch checks**: check every launch; a failed one (over-limit shared memory: "invalid argument") times like a very
  fast kernel.
- **Hints and splits**: software L2 prefetch slowed every stream tried; with dirty lines in L2, evict_first helped large
  TMA streams (10–12 %) and 256-bit LDG (4.58 → 5.70 TB/s). Some SMs stay slower than others, so a dynamic work queue
  beat a static split by 5 %.
- **Toolchain**: build with the deployment's compiler for the exact target: `-gencode arch=compute_100a,code=sm_100a`
  (B200 / GB200), `compute_103a,code=sm_103a` (B300 / GB300), or `compute_100f,code=sm_100f` for one binary on both
  from the features they share (no `kind::i8`, no K = 96). Plain `-arch=sm_100a` / `sm_103a` / `sm_100f` also embeds
  generic PTX, which rejects tcgen05 ("not supported on .target 'sm_100'" / "'sm_103'"). CUDA 13 removed
  `cudaDeviceProp::clockRate`; use `cudaDevAttrClockRate`.

## 6. Testing synchronization

- **Perturb timing.** Repetition misses races: 13 M calls never hit one that a perturbed build hit on its first call.
  Delay one warp role, one CTA class or a random quarter of warps at entry or at the handoff under suspicion, replay
  under a timeout, and check that the perturbation catches a known-bad version (in case 11: delays of 8k–20k cycles,
  ~100 replays per configuration).
- **Pressure**: hold SMs with spinning CTAs, co-run a bandwidth-heavy kernel, and soak the new kernels all together:
  in one case the full set failed within 150 s in 5 of 5 runs, while 10–15 min soaks of single kernels and pairs did
  not.
