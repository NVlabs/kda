---
name: sm90-hardware
description: >-
  Measured limits and kernel pitfalls of Hopper GPUs (SM90, H100 / H200 SXM) where datasheets or intuition
  mislead: real HBM, tensor, MUFU, L2, per-SM feed and NVLink ceilings; behavior at the 700 W board power
  limit; register-file contention from wgmma accumulators; ptxas silently serializing wgmma; PDL, carveout
  and residency traps; PTX memory-model rules; microbenchmarks and CPU-only SASS / PDL checks. Use when
  writing, tuning or reviewing a Hopper kernel or judging whether it is at the hardware limit. Not for:
  engine design (engine-design), engine profiling (engine-profiling).
---

# SM90 (Hopper): measured limits, kernel internals and pitfalls

Example numbers were measured on one 8×H200 SXM node (700 W, NVSwitch, driver 580, CUDA 13.0, ptxas 12.4 / 13.0); treat them as orders of magnitude and recalibrate a new machine with `reference/microbench.md` §1. H100 SXM shares the compute side, not the HBM; other Hopper boards differ in SM count and power cap (H100 PCIe: 114 SMs, 300–350 W), so re-derive any rule that depends on them.
Terms: WG = warpgroup (4 warps); SMSP = SM sub-partition (4 per SM); RS / SS = wgmma A operand from registers / shared memory; "at the power limit" = pinned at the board cap with throttle reason 0x4 (SW power cap).

| File | When to read |
|---|---|
| `cases.md` | how a rule was established, its conditions and counterexamples |
| `reference/measured.md` | all measured numbers and their conditions |
| `reference/microbench.md` | microbenchmarks, calibration, causal profiling, SASS checklist |
| `reference/w4a16-moe.md` | an example kernel study: 4-bit-weight × BF16 MoE, and off-the-shelf libraries compared |
| `tools/README.md` | CPU-only checks: did an edit change the SASS; is the PDL contract intact |

## 1. Measured ceilings: do not compute from the datasheet
- **1.1 HBM reads, H200: estimate ~4.5 TB/s** of the rated 4.8; scattered cp.async gathers 4.1–4.3. H100 SXM (rated 3.35): re-measure. → `reference/measured.md` §1
- **1.2 Tensor rates with real operands**: BF16 GEMM 650–695 TF/s, FP8 1,171–1,220 (datasheet 989 / 1,979).
- **1.3 Clocks**: in heavy kernels the effective SM clock ≈ NVML reading × 0.88 (measured peaks already include it). Below ~1.5 GHz memory-bound floors scale with the SM clock too (probably because L2 and crossbar share its domain); state the clock with every floor (case 30).
- **1.4 MUFU.EX2 ≈ 2,100 exp per clock per GPU** (the documented 16 per clock per SM): ~3.0e12 exp/s at a 1.42 GHz effective clock, and 1.27–1.40× slower beside full-rate fp32-accumulating wgmma (§4).
- **1.5 L2**: only ~32–40 MB of the nominal 50 MB stays resident.
- **1.6 Per-SM feed limits small-M kernels**: TMA from L2 ~63–71 B/clk/SM (33–38 when every SM fills through cluster multicast), LDG ~31 (cases 3, 4).
- **1.7 SMs are not equally fast**: equal-work CTAs finished up to ~10 µs apart, always on the same SM pairs. Claim work dynamically.

## 2. FP8
- **2.1 On sm_90 e4m3 `mma.sync` expands into conversions + FP16 HMMA** (one kernel 1.85× slower); use wgmma.

## 3. The board power cap (700 W on H100 / H200 SXM): time ≈ joules ÷ power
- **3.1 Tight large-batch prefill, GEMM, MoE and attention run at the limit** (prefill steps 669–696 W at 1,573–1,619 MHz); a less optimized engine may not (unmodified SGLang drew 581–584 W in the same setup), and small-batch decode varies with code and method. Check the throttle reason (0x4) and re-measure with ≥ 10 s aggregates.
- **3.2 At the limit energy share ≈ time share**: deleted work and stalls where every GPU idles pay about in full; balancing, overlap and removing waits while other GPUs work pay far less (a waiting GPU draws ~105–160 W, like idle). State the energy basis you quote (`reference/measured.md` §3; case 8).
- **3.3 The governor reacts in ~100–150 ms**, so one long prefill runs at one clock: judge prefill kernels by locked-clock cycles. Clock sensitivity differs by kernel (`reference/measured.md` §3).
- **3.4 Between equal-work GPUs, per-GPU clock jitter causes most barrier waits** (sd 2–3.5 %, 10–20 ms, independent across GPUs; MoE waits may be routing imbalance): a synthetic probe (8 GPUs, GEMM bursts + a small all-reduce every ~13 ms) waited 4.4–5.5 % vs 1.2–1.3 % for a 4-GPU locked-clock control (case 26).

## 4. Register-file contention from wgmma accumulators
- **4.1 Fact**: during full-rate fp32-accumulating wgmma, other instructions on the same SMSP that write general registers slow ~2× (two registers ×3.3, predicate-only ×1.15), for RS or SS, same or other warp. The MMA slows too beside real dequant: RS up to ×1.24 at N = 24, SS ≤ ×1.08 (case 1).
- **4.2 It is not issue-bound** (50 % issue at N = 32): a deleted instruction saves ~2 cycles only if it writes a general register; uniform / control instructions are nearly free.
- **4.3 Consequence**: dequant, softmax and epilogues overlap MMA only partly, and restructuring across warps (ping-pong, more consumer warpgroups, a separate dequant warpgroup) stays within 7 %.
- **4.4 How to tell**: swap `.f32.bf16.bf16` for `.f16.f16.f16` (timing only); if most of the loss disappears, it is accumulator write-back. ncu has no counter for it (`reference/microbench.md` §2).

## 5. ptxas: silent serialization and whole-function cliffs
- **5.1 ptxas may serialize every wgmma in a function, reporting only one warning in C7510–C7520** (NVRTC: `--ptxas-options=-v`). Triggers: runtime scale-d zeroing or non-wgmma accumulator writes (C7515); in-branch ones (C7520); a `__noinline__` loop body; in-flight wgmma registers crossing the back edge; TMA ring slots not dividing the unroll (C7513); register shortage (C7512) (case 11).
- **5.2 setmaxnreg, like wgmma, is `.aligned`** (a condition that can differ within the warpgroup is undefined behavior), and ptxas applies its budget only in branches it can prove warp-uniform: `if (threadIdx.x < 128)` compiled to the launch limit and spilled 256 B; branching on `__shfl_sync(~0u, threadIdx.x >> 7, 0)` spilled nothing. With an unprovable role branch, ptxas 13.0 refused regions above the launch bound (C7602); `.inc` waits forever if total demand exceeds the launch allocation (case 28).
- **5.3 Scheduling is whole-function**: deleting dead code added 27–120 R2UR (register-to-uniform-register moves) per hot-loop iteration. Compare the hot-loop SASS signature with the baseline on every change (`tools/`; `reference/microbench.md` §6; case 16); trust microbenchmarks only for ≥ 7 % effects with an identical signature, since signs can flip (case 18).
- **5.4 Keep descriptors in uniform registers** (else an R2UR per HGMMA); a spill in the stage loop costs 5–12 % per stage.

## 6. Memory paths
- **6.1 Feed RS-wgmma from smem, not LDG into registers**: in the SASS seen, every `WARPGROUP.ARRIVE` waits on the LDG scoreboard, one L2 round trip each; 1.3–1.5× slower (case 3).
- **6.2 The GEMV wall depends on M**: M ≤ 64 is HBM streaming of cold weights; M ≥ 128 is per-SM smem traffic (TMA writes + wgmma reads share 128 B/clk) (case 4).
- **6.3 Small copies beside a big stream**: cp.async from another warp, not small TMAs (16 per stage cut 4.6 TB/s to 3.61).
- **6.4 132 CTAs read DRAM in lockstep**: each work-item boundary costs ~0.75 µs (case 5).
- **6.5 L2 prefetch runs on the issuing SM's TMA (~0.25 TB/s per SM)**: spread it over CTAs; prefetch the second wave, not the first (case 6).
- **6.6 Flush L2 by reading**: a write flush (`zero_()`) adds ~5 µs of dirty lines and fakes gains (case 7).

## 7. PDL and kernel boundaries
- **7.1 Never read predecessor-written data with `ld.global.nc` / `__ldg`** (also inferred from `const __restrict__`): `.nc` asserts read-only data for the kernel's lifetime, so ptxas may hoist it above the wait, `cudaGridDependencySynchronize()` (PTX `griddepcontrol.wait`). Use plain `ld.global` after the wait (case 10).
- **7.2 Check where the wait (ACQBULK) lands in SASS**: with ptxas 13.0 in one kernel, a register-destination prefetch load written before the wait ended up after it. cp.async, TMA, `prefetch.L2` or a control dependency between load and wait keep it early.
- **7.3 Reading predecessor output before the wait needs its own synchronization.** Per PTX ISA 9.5 §9.7.15.14, a release fence preceding the trigger, `cudaTriggerProgrammaticLaunchCompletion()` (PTX `griddepcontrol.launch_dependents`), synchronizes with the start of the dependent grid if its scope is gpu and both grids have the same memory synchronization domain, or if its scope is sys. Only the CTA's first `launch_dependents` has an effect, so the fence must precede it, and it covers only writes ordered before the fence. Or use per-block ready counters + acquire. Scan with `tools/pdlcheck.py`.
- **7.4 Transitivity**: if every variant of the immediate predecessor waits before it triggers, data from two or more kernels back may be read before your own wait; one variant that triggers at entry silently breaks this (reasoned from completion order, matched by 2,128 bitwise graph replays; case 29).
- **7.5 Residency limits PDL more than release latency** (0.26–0.55 µs): when the predecessor fills the register file, PDL saves only launch latency (constructed test: the successor started 0.05–0.16 µs before the predecessor ended). A predecessor without smem under the default shared-memory carveout (`cudaFuncAttributePreferredSharedMemoryCarveout`) blocks a successor needing smem for its whole run; carveout carries over to later kernels, so set it only for that case (cases 10, 21).
- **7.6 Persistent fusion is often slower**: each L2 + flag exchange costs 1.5–2.5 µs, and SMs free only when the last CTA ends. Keep combine a separate kernel where only the last block waits and the others merge via ready-counter acquire (cases 10, 19).
- **7.7 Triggering at entry is not free**: it squeezed the next kernel onto 32–67 SMs.

## 8. Memory model and spec violations that tests miss
- **8.1 A 16 B vector store is not single-copy atomic**: the PTX memory model (ISA 9.5 §8.2.4) relates scalars of ≤ 64 bits and treats vector accesses as per-element accesses in unspecified order. Keep data + flag in one 8 B word, written and read by single 64-bit strong scalar accesses (`.volatile`, or `.relaxed` at a scope including both threads); NCCL LL's 16 B vector accesses to such pairs work on current hardware, outside the ISA guarantee.
- **8.2 cp.async completes only via `cp.async.wait_group` / `wait_all` or a tracking mbarrier**; `fence.proxy.async` orders proxies and completes nothing.
- **8.3 Bi-directional proxy fences act only in the executing thread**: every lane that issues bulk copies after lane 0's acquire fences for itself. Seen in SASS: `fence.proxy.async` without a state space also waits for in-flight cp.async; `.shared::cta` does not.
- **8.4 Put `fence.proxy.alias` between a multicast write and a unicast read** of the same memory: a constructed test without it produced 31.48 M wrong vectors, while production-style polling showed none (case 23).
- **8.5 A release covers only the releasing thread's writes and writes ordered before it** (e.g. by `bar.sync`); one warp releasing (`fence.acq_rel` + relaxed red) for another warp's stores gave wrong results (their synchronization was not recorded; case 23).
- **8.6 Plain runs pass**: `cp.async.bulk.shared::cluster.shared::cta` targeting the issuing CTA itself (e.g. cluster size 1) is not allowed: the destination must be another CTA of the cluster. **Found only by reading the spec, never reproduced**: a shared-to-shared bulk copy completing via `mbarrier::complete_tx` is not tracked by bulk async-groups, so `wait_group.read` does not guard CTA exit; use a cluster barrier (case 23).
- **8.7 Review synchronization and perturb timing**: check every synchronization point against these rules and delay one role at a time.

## 9. Cluster / DSMEM
- **9.1 Fewer clusters fit than SM count suggests**: at 1 CTA per SM, size 4 fit 30 (`cuOccupancyMaxActiveClusters`, one configuration; query yours).
- **9.2 Cross-CTA arrives with `.release.cluster` stalled wgmma** (+6…+9 µs); arriving with the default `.release.cta`, each thread on only one CTA's barrier, removed it (both changes made at once). A `.cta`-scope release does not publish plain writes to other CTAs: use it only for "slot read" signals and cluster scope to publish data.

## 10. Attention: MUFU and the fixed chain
- **10.1 Small-batch multi-token verify attention is not bandwidth-bound**: count exp per byte of K/V. At small batch everything but the tile loop (the serial chain sequence lengths → split-KV plan → page table → K/V fetch, plus the merge) took 74–83 % of the time, and the loop itself is instruction- and MUFU-bound (from a separate analysis, not re-measured; case 20).

## 11. NVLink / NVSwitch (one 8-GPU node)
- **11.1 Per-GPU ingress tops out at 323–330 GB/s**; single-source multicast egress at ~85–100 GB/s on 8 GPUs (more multicast objects did not help, tested on 4 GPUs only): broadcast large data as unicast slices, then multicast from every GPU (case 13).
- **11.2 Write full rows**: fragmented 16 B remote writes reach 99–105 GB/s, full rows 361–369 (case 15).
- **11.3 Carry the flag in the data** (~0.64 µs vs ≥ 1.58 µs separately). `st.release.sys` slows with the GPU's in-flight remote writes (1.8 µs idle, 20 µs behind multicast traffic) (cases 13, 22).
- **11.4 Small collectives**: NCCL ring LL took ~16 µs at 64–256 KB, a one-hop kernel 3–4 µs (case 14).
- **11.5 Compiling is not having the semantics**: ptxas 13.0 accepts `.acc::f16` on BF16 `multimem.red` and emits the same SASS as without it (`REDG.E.ADD.BF16x8.RN.STRONG.SYS`), silently ignoring it; the PTX ISA defines `.acc::f16` only for FP8 `multimem.ld_reduce`, and not on sm_90.
- **11.6 Measure all-reduce thresholds at the target GPU count**: in push all-reduce each rank receives the other W−1 copies, so 8 GPUs ran up to 1.61× slower than 4.

## 12. Measurement and kernel-level profiling (→ `reference/microbench.md`)
- **12.1 Match power, clock, data and neighbors to the real load**: back-to-back single-GPU runs hit the power limit while loaded-engine heavy kernels ran at 1,360–1,660 MHz; all-zero operands cut wgmma energy 57–59 %; TMA fills beside SS wgmma slowed it 7–12 %. Report the clock with every µs (cases 9, 24, 27).
- **12.2 Causal profiling by in-kernel stall injection**: spin per warp role or phase at a clock locked below throttling; the slope is the exposed fraction. Points right after a polling loop inflate it 2–8×.
- **12.3 ncu defaults to `--clock-control base`** (~1.36 GHz on H200); use `--clock-control none`, and ncu for ratios only.
- **12.4 Judge a copy by its dependency edges and contention, not its duration** (case 25).

## 13. Is the kernel at its limit?
- **13.1 Measure the bound on the same GPU**, by kernel type:
  - memory-bound: max(zero-compute stream of the same bytes, the same structure computing without reading);
  - prefill attention: exp count ÷ MUFU rate;
  - GEMM / MoE at the power limit: the same structure computing without reading, timed at the cap (BF16 pure wgmma on resident operands: ~829 TF/s at 700 W). Not FLOP × ~1.0 pJ/FLOP ÷ power: that figure is cuBLAS's own whole-GPU energy, so cuBLAS scores 1.00 against it by construction;
  - communication: max(2.32 µs per one-hop transfer with the flag carried in the data, a pure multicast write of the bytes); subtract the measured rank skew from the observed time before comparing.
- **13.2 Once the middle section is at the wall, the gap is at the edges**: late first data, tail, last wave, combine (case 5).
- **13.3 What is reachable sits below the bound: measure the ladder.** Dense BF16 GEMM at 700 W, TF/s: pure wgmma 828.5 → + barrier 824.8 → + L2 → smem 729.9 → + HBM reads 700.4 → + output write 687.0; cuBLAS 689.1. Barrier and L2 → smem cannot be avoided on Hopper (the registers hold one 128 × 256 accumulator tile; only 2-CTA clusters fill all 132 SMs, so one operand is shared), which puts the reachable rate near 715 TF/s: cuBLAS is 1.20× the bound but ~1.04× reachable, and a hand-written GEMM only tied it (case 31).
