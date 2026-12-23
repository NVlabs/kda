# Cases

When to read: a `SKILL.md` item cites (case N) and you need its numbers and conditions. Values are measured unless
marked estimated; they illustrate the method, so do not reuse them as limits of another setup.

Labels:
- **GB300**: one GB300 (sm_103a, 152 SMs, driver 580, CUDA 13.2, ncu 2026.3.1): a nine-cell kernel-writing round and
  microbenchmarks. Scripts named here ship with the sm100-hardware skill.
- **B300**: ncu 2026.3 measurements from an earlier profiling guide.
- **H200, earlier project**: H200 SXM at its 700 W board cap (driver 580, CUDA 13.0). Kept only where it shows a method
  no GB300 case shows.

Contents: 1 holding the SM clock · 2 timers, L2 state, noise · 3 instruction cost · 4 overlap tests · 5 stall injection,
GB300 · 6 stall injection, H200 · 7 microbenchmark and stamp traps · 8 profilers · 9 floors · 10 a GEMM ladder ·
11 stopping · 12 reading ncu reports

## 1. Holding the SM clock (GB300)
- The experiment used the profiler to control clocks. Check the available
  clock controls on the system where you repeat it.
- Profiler-held lock: `ncu --clock-control base --cache-control none --launch-count 1 --metrics gpc__cycles_elapsed.max`
  profiled the first kernel in 1 pass and held 1,255–1,260 MHz for every later launch, through 100 replays of a 20-node
  graph and after 1 s of host idle (2,070 with `boost`), in C++ programs and in Python programs whose first kernel was
  torch's own (sm100-hardware `scripts/clock_check.cu`). The same command without `--metrics` ran the default sections
  in 10 passes and the clock stayed at 2,065 MHz; a kernel filter that matched nothing held nothing. The held clock
  covered every process on the GPU while the profiled one lived: a child it spawned read 1,256–1,259 MHz with ncu
  following children or not (`--target-processes application-only`), and a task benchmark started as such a child passed
  all its workloads with 230 nvidia-smi samples at 1,260 MHz over 119 s; when ncu instrumented the benchmark's own
  CUPTI-timed workers instead, they failed with `ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`.
- Host cost under the lock: 52.8–59.6 µs per eager launch or graph node by CUDA events, the GPU idle in between
  (sm100-hardware `scripts/launch_cost.cu`); 51.6–109.5 µs in another program. A ~50 ms blocker queued first left, for
  an empty kernel, +0.44 µs per eager launch at boost and +0.90 at base and +3.24–3.25 µs per graph node. Up to 1,000
  queued graph nodes the events matched the in-kernel GPU period (207 µs per replay); at 2,000 they read 521–528 µs with
  the GPU idle between launches, even behind a blocker longer than the enqueue.
- Power, all 152 SMs, free clock vs base lock (sm100-hardware `scripts/clock_check.cu`; cuBLAS GEMMs 16384³ from torch):

  | Load | Free clock | Base lock |
  |---|---|---|
  | tcgen05 BF16 at full rate, 9 s | in-kernel 1,912 → 1,798 MHz; nvidia-smi 1,942 MHz, 1,359–1,375 W, reason 0x4 | 1,259 MHz (slowest CTA 1,240), 815–822 W |
  | BF16 GEMM, 30 s | 1,492–1,552 MHz, 1,363 W, 0x4; 1,800 → 1,688 TFLOPS | 1,260 MHz, 1,087 W; 1,423 TFLOPS throughout |
  | FP8 GEMM, 30 s and 120 s | 1,447–1,470 MHz, 1,370 W, 0x4; 3,508 → 3,217 TFLOPS | 1,260 MHz, 1,135 W, 66 °C; 2,786–2,794 TFLOPS |

  A boost lock under the full tcgen05 load read 1,876 MHz in the first 0.1 s, then 1,768–1,838, like the free clock.
- Cycle counts of SM-internal microbenchmarks were identical plain, boost- and base-locked (0–1 % spread)
  (sm100-hardware `scripts/mma_cost.cu`, `scripts/overlap.cu`, `scripts/handoff.cu`).

## 2. Timers, L2 state and noise (GB300, H200)
- Eager vs graph: the harness notes eager spans "moved 7-38% with warmup count and host idle alone, while the GPU work
  underneath was stable to 0.04%"; eager 1.41–1.44 µs vs graph replay 1.02–1.18 µs for one kernel.
- Events: 7.81 µs vs a 3.78 µs in-kernel span; a tiny kernel read 5.79 µs; 90.4–93.3 µs vs 85.54 µs by CUPTI on a 537 MB
  stream. Back to back, events equal the GPU period: 200 launches 0.86 µs per graph node by events, 0.83 by in-kernel
  stamps (sm100-hardware `scripts/launch_cost.cu`).
- CUPTI spans fall on a 32 ns grid (printed medians of an even count fall half-way between steps); the CUPTI span
  exceeds the in-kernel span by 0.51–1.01 µs.
- L2 state: a 4.72 MB copy 3.54 µs after a zero-fill flush, 2.50 after a read flush, 2.43 warm; a 537 MB read-only
  stream wrote 3.27 MB of dirty lines back after the zero-fill flush; 2 ms of idle did not drain them.
- Noise: identical code within ±0.5 % in one job; 3–5 % run to run and ±10 % at small sizes across placements; the same
  copy 3.12–4.06 µs in four jobs; an unused macro moved a kernel 0.4 µs; a 3 % gain at one size was noise on a 4 × 4
  re-run. Interleaved A/B over fresh placements in rotated order worked.
- A failed launch left stale numbers that looked like a fast kernel.
- H200, one kernel's two variants with the same inputs: median B/A was 1.030 with warm L2 (events or CUPTI) and 0.985
  free / 0.997 locked with cold L2 (CUPTI, the task's timer), in every one of six paired trials: the L2 state chose the
  winner. A 1,500 MHz lock narrowed the paired B/A spread in this test (relative IQR 0.058 → 0.032 % and 0.160 → 0.098
  %) and left it unchanged in another, at three shapes, where the free clock stayed at 1,980 MHz.

## 3. Instruction cost depends on details (GB300)
- One operand-placement example: tcgen05.mma (BF16, K = 16, M = 128 per CTA) at N = 64 cost 48 cycles with A in shared
  memory and 32 with A in tensor memory, because the shared-memory operand bytes, not the math, set the rate below N =
  128 (sm100-hardware `scripts/mma_cost.cu`). The full table is in the hardware skill.
- Issue form: from an `if (threadIdx.x == 0)` region ptxas wrapped each MMA in its own ELECT loop: 4 MMAs took 216
  cycles instead of 71, and N ≤ 64 ran at 57.08–59.09 cycles per MMA (sm100-hardware `scripts/mma_cost.cu`).
- How a probe misleads: earlier single-thread probes found "56.8 cycles per MMA for N 16–96" and "64.4 for N ≤ 64",
  which read like a hardware floor; they were the issue cost.

## 4. Overlap tests (GB300, H200)
- GB300, one SM, an MMA warp at N = 256 (128.1 cycles per MMA alone) and eight worker warps, two per sub-partition, each
  work calibrated to the MMA stream's duration (sm100-hardware `scripts/overlap.cu`):

  | Work | Work × | MMA × | Together ÷ sum(alone) |
  |---|---|---|---|
  | FFMA, 116.94 lane operations per clock per SM | 1.000 | 1.976 | 0.998 (serial) |
  | MUFU.EX2 | 1.085 | 1.000 | 0.541 |
  | int4→bf16 dequant mix | 1.046 | 1.023 | 0.523 |
  | tcgen05.ld | 1.079 | 1.000 | 0.539 |

- Naming the resource, one variable at a time (sm100-hardware `scripts/overlap2.cu`); FFMA rates are lane operations per
  clock per SM (÷ 32 for warp instructions). FFMA warps only on the three sub-partitions without the MMA warp ×1.000
  (75–85 per clock); 1 or 2 FFMA warps on its sub-partition ×1.058–1.107 (20.5–99.8 per clock, alone or with the same on
  every sub-partition); 3 on every sub-partition ×1.986 (113.7 per clock); IMAD, HFMA2, LOP3 or a 2-chain FFMA beside it
  ×1.002–1.016; with two FFMA warps per sub-partition, queuing 128 MMAs before the workers started changed nothing
  (×1.107 → ×1.108); at ×1.986 the MMA warp spent 1.02 M cycles in its issue loop vs 0.50 M alone. An issue-bound MMA (N
  = 64, A in TMEM, 45.10 cycles per MMA) slowed ×1.711 with two FFMA warps per sub-partition and ×1.203 with a 2-chain
  FFMA. Conclusion (inferred): issue arbitration on that sub-partition.
- H200, earlier project (wgmma): one warpgroup ran register-sourced wgmma, another the stream under test: LOP3 ×1.95,
  IMAD ×2.02, FFMA ×1.99, predicate-only ISETP ×1.15, MUFU.EX2 ×1.27–1.40. Controls that each change one property: f16
  accumulation (half the accumulator registers) dropped it to ×1.05–1.31, while scale-d = 0 and A from shared memory
  barely changed it, so the contended resource was the accumulator write-back to the register file.

## 5. Stall injection on a memory-bound warp-specialized kernel (GB300)
- Kernel: a TMA producer warp → MMA warp → epilogue warps pipeline, persistent CTAs, streaming an operand several times
  the L2 size; ~216 ring stages and ~14 output units per CTA. A `clock64` spin of N cycles compiled in at one point.
  Times are in-kernel spans (14 runs); cycles are estimates, µs × the clock probed before and after the run. Base kernel
  78.0 µs boost-locked (77.8 plain).

  | Point (per stage unless noted) | ΔT µs, N = 100 / 200 / 400 / 800, boost | Segment slopes, boost | Same, base lock |
  |---|---|---|---|
  | Producer, after the empty-slot wait | +0.4 / +1.4 / +18.8 / +61.8 | 0.03* / 0.10 / 0.86 / 1.06 | 0.81* / 0.80 / 1.09 / 1.02 |
  | Producer, after the TMA issue | −0.1 / +0.6 / +18.3 / +61.3 | −0.01* / 0.06 / 0.87 / 1.06 | 0.72* / 0.83 / 1.12 / 1.00 |
  | MMA issuer, after the full-slot poll | +3.8 / +11.6 / +37.0 / +81.6 | 0.37* / 0.75 / 1.22 / 1.07 | 2.22* / 0.85 / 1.15 / 1.02 |
  | MMA issuer, after MMAs + commits | +3.5 / +11.6 / +36.4 / +80.6 | 0.34* / 0.78 / 1.19 / 1.06 | 2.22* / 0.84 / 1.14 / 1.00 |
  | Epilogue, after releasing the accumulator (per unit) | +0.1 / 0.0 / +0.4 / +0.2 | ~0 (noise ±0.7 µs) | ~0 |

- Starred 0–100 segments cross a binary change and are not usable: from N = 0 to N > 0 the spin stopped ptxas unrolling
  the producer and MMA loops (2,000 → 1,840 / 1,896 instructions) and renamed ~600 epilogue lines; across N = 100–800
  only the spin's compare immediate changed.
- Denominator: MMA slopes divide by 215.6 stages per CTA; the producer points run ~6 fewer times (the first ring lap is
  issued before the loop), so their slopes divide by ~209.6 visits (computed from the recorded slopes × 215.6 / 209.6).
- Timers disagree in detail: graph replay behind a blocker gave 0.177 for the producer's boost 100–200 segment where the
  in-kernel span gave 0.098 (both per 215.6 visits).
- Reading: the producer absorbs most of a 100 → 200-cycle stall per stage and little beyond; the MMA issuer is mostly
  exposed from 100 on; the epilogue showed no resolvable timing change from 100 to 800 per unit (its 0 → 100 build
  differs, so this bounds nothing for the original kernel). At the base lock (85.34 µs, against 77.98 at 2,066 MHz) the
  producer's 100–200 slope is 0.80–0.83: memory latency costs fewer cycles there, so the slack in cycles shrinks. A spin
  right after a poll gave the same slopes as one before it (±0.03).

## 6. Stall injection, H200, earlier project
- Delaying one warpgroup cost 2.2–2.6× the injected amount (the phase relationship between warpgroups); negative slopes
  occur (a kernel that starts polling 1 µs later finished 1 µs earlier, slope −0.29 at that point); points right after a
  polling loop inflated slopes 2–8×, since the loop has no reconvergence point and divergent lanes spin serially;
  injecting on one GPU only of a multi-GPU kernel gave 0.2–0.8 for the segment after the wait.
- Clock: heavy kernels were locked at 1,200 MHz, below throttling; `-lgc 1500` on a heavy GEMM gave only 1,380–1,395
  MHz, so verify the clock after locking.

## 7. Microbenchmark and stamp traps (GB300, H200)
- The same grid-stride read loop: 1.40 TB/s with 1 CTA × 256 threads per SM, 4.88 with 1 × 1,024, 6.79–6.83 with 2 ×
  1,024 or 8 × 512.
- A 6-load probe timed exactly like an empty kernel: the compiler had deleted the loads.
- Stamps: `%globaltimer` stepped 32 ns in some jobs and 256 ns in others; a stamp without a `"memory"` clobber moved;
  stamps shifted the kernel 0.3–0.5 µs and a full trace build 1.3–38 µs; a lane-0 stamp branch left the warp split and
  slowed later shuffles until the stamp reconverged. Compile-time early exits timed with the target's timer attributed
  time better; an early exit before a cluster rendezvous crashed.
- H200, earlier project: constant operands were folded (an impossible 1.28 IPC IMAD); a literal-zero scale-d let ptxas
  delete the MMA; all-zero operands cut tensor energy 57–59 % and were compressed 4× by the memory system; a one-line
  change elsewhere moved ptxas scheduling ±5 %, and one variant was −5…−8 % in the microbenchmark but +5.3…+5.9 % in the
  full kernel.

## 8. Profilers (GB300)
- ncu timing: 4.42–5.82 µs under ncu vs 3.20–4.27 µs by CUPTI; kernels under ~15 µs read 1.2–2.6× longer than in the
  application's CUDA graphs, kernels of 70 µs and more agreed.
- ncu use: without `-k` it profiles every kernel; allow extra time for `--set full`.
  Per-line warp-state samples need `--section SourceCounters`
  (`--warp-sampling-interval` sets the period; `--sampling-interval` is rejected); without a writable HOME ncu only
  warns; dirty-L2 write-backs show only with `--cache-control none`; ncu rated a measured 5.63 TB/s stream at 71.11 %
  "DRAM Throughput"; 2026.3 writes `.ncu-repz` when `-o` has no extension; its default `--clock-control` is `boost`.
- nsys: attaching with `nsys start` deadlocked in CUPTI, in-process capture with `--capture-range=cudaProfilerApi`
  worked; under PDL one kernel showed 19.3 µs duration but 1.6 µs exclusive; `--cuda-graph-trace=node` hung on some
  nodes and `graph` mode loses per-kernel times.

## 9. Floors that did not hold, and floors in use (GB300, H200)
- GB300: headroom first estimated as bytes or FLOPs ÷ measured peaks was corrected both ways once the stock kernels were
  timed: a non-GEMM kernel from 2.3× to 1.4×, and a small-M GEMM pair from ~1.5× to 3–5× because its GEMMs fill less
  than one wave and are latency-bound.
- GB300 floors in use: finished kernels ended 0.25–0.34 µs, 0.6–8 % and 1.5 % above a same-bytes copy timed the same
  way. At 6 rows a 2.08 µs kernel sat 0.10 µs above a 1.98 µs copy; the copy already includes its launch, so adding the
  0.90 µs empty kernel would put the floor above the kernel.
- H200, earlier project, self-referential and borrowed bounds: the BF16 datasheet's 989 TF/s measured 809–830; a bound
  of FLOP × the vendor GEMM's own energy per FLOP scored a kernel ≈ 1.00 by construction while it sat well below its
  compute-only bound; "bytes read 1.00× ideal" coexisted with a clear gap to a zero-compute read stream; and a library's
  GEMMs used far less memory bandwidth than a hand-written kernel at the same shapes, so library speed is no floor.

## 10. The ladder for a dense BF16 GEMM (H200, earlier project)
- 4096 × 8192 × 8192, variants alternated on one GPU at the power cap, medians, TF/s: compute-only on resident operands
  828.5 → + barrier 824.8 → + cache-to-shared-memory transfer 729.9 → + main-memory reads 700.4 → + output write and
  tail 687.0; vendor library 689.1.
- Unavoidable there: the barrier and the transfer (the register file holds one 128 × 256 accumulator tile; only 2-CTA
  clusters fill every SM). Reachable ≈ 715 TF/s (estimated). The library's time was 1.20× the theoretical time and 1.04×
  the reachable one (0.83 and 0.96 of their speed).

## 11. Stopping (GB300, H200)
- GB300: after a plateau the usual ideas lost: output pre-stores, flat splits, L2 prefetch, register caps.
- GB300: speedups on rarely hit sizes (1.5–1.8×) did not transfer to the common sizes (0.8–1.2×); a baseline with extra
  copies inflated small-op speedups.
- H200, earlier project: compiler scheduling alone moved microbenchmarks ±3 %, so differences inside that band were
  confirmed paired on the real kernel before any stop decision.

## 12. Reading ncu reports (B300, GB300, H200)
- B300, a cuBLAS GEMM (3.46 waves): 88 % of the stall samples `long_scoreboard` and 75 % of all samples at mbarrier
  waits, while the tensor pipe was busy 94 % of the SMs' active cycles but 79 % of elapsed: the last wave filled 46 % of
  the CTA slots, leaving 13.5 % of the CTA-slot time idle. The warps waited because the tensor pipe was the limit.
- B300, a producer / consumer test kernel (one producer warp, four consumer warps, a 4-stage ring): with a slow producer
  the consumers spent 98.6 % of their samples at the "tile full" mbarrier and the producer 99 % working; with slow
  consumers the producer spent 78 % at "slot empty". The producer collected ~12.5 % of the samples and each consumer ~22
  % either way: warp 0 shared its sub-partition with warp 4.
- GB300 tails, an FFMA kernel at two CTAs per SM: a partial last wave (324 CTAs, 1.07 waves) gave 46.7 % of CTA slots
  idle from quantization, an SM active share of elapsed of 71.1 % and SM active cycles min / max over the average of
  0.94 / 1.41; its timeline ran full for two thirds of the kernel, then at ~13 %. One CTA with 8× the work (152 CTAs)
  gave an active share of 13.1 % and max / avg 7.65; its timeline ran full for an eighth, then on one SM. The ncu CLI's
  PM Sampling section printed only its interval (2 µs), buffer size and pass groups; the series came from the Python API
  (`scripts/plot_timeline.py`), or from the raw page with `--print-metric-instances details`.
- GB300, a 9.8 µs GEMM at 0.95 waves whose timeline stayed at 0.95–1.0 SM activity for 7 of 8 samples: ncu read an SM
  active share of elapsed of 63.9 % and `sm__cycles_elapsed.avg.per_second` 1.976 GHz while the in-kernel clock was
  2,070 MHz; about 3 µs of ncu's duration was launch and drain.
- H200 (sm_90a, driver 580): under a host lock of 1,500 MHz, ncu with its default clock control profiled at 1.81 GHz
  (57.9 µs) and with `--clock-control none` at 1.50 GHz (69.5 µs). The card snapped lock requests to its supported
  clocks (1,501 → 1,515; anything above 1,830, including the listed 1,845–1,980, → 1,830) while it ran free at a steady
  1,980 MHz under light loads (≤ 342 W).
