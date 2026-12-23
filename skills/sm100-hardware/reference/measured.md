# GB300 (sm_103a) measurements

Measurements used a single GB300 with 152 SMs, CUDA 13.2 and Nsight Compute
2026.3.1. Clocks varied unless a row specifies a fixed clock. For those rows,
Nsight Compute held the clock using `scripts/lock.sh`.

**Probe (last column).** The script in `scripts/` that reproduces the row or part of it; blank: no shipped
reproducer (most such rows were measured while writing kernels).

**Timing (column T).** J: CUDA-graph replay timed by the CUPTI span (first kernel start to last kernel end), median of
20 replays (the harness default; `fixed_costs.py` used 40) after 5 warm-ups, median of 3 trials, with a 2×L2 zero-fill
before each replay (L2 left dirty). Jc: as J with a read flush (L2 clean). Jw: as J without a flush. E: CUDA events. K:
in-kernel %globaltimer span, first CTA start to last CTA end. clk: clock64 cycles in the kernel. N: Nsight Compute. smi:
nvidia-smi / NVML.

## 1. Device and toolchain

| Value | Condition | Probe |
|---|---|---|
| 152 SMs, 76 TPCs; L2 135,528,448 B; max persisting L2 84,705,280 B | | `device_probe.cu` |
| Shared memory 232,448 B per CTA (opt-in), 233,472 B per SM | | `device_probe.cu` |
| Static shared memory counts against the per-CTA limit and is padded to 1 KB: 512 B static + (232,448 − 512) B dynamic failed with "invalid argument" | | |
| 65,536 registers and 2,048 threads per SM; a 1,056-thread CTA fails to launch | | |
| Cluster size up to 8 portable, 16 with the non-portable attribute | | |
| Memory clock 3,996 MHz, 7,936-bit bus; power limit 1,400 W | | `device_probe.cu` |
| CUDA 13.2: `cudaDeviceProp::clockRate` no longer compiles; `cudaDevAttrClockRate` works | | `device_probe.cu` |

## 2. SM clock

| Value | Condition | T | Probe |
|---|---|---|---|
| 2,070 MHz max | | smi | `device_probe.cu` |
| `ncu --clock-control base` 1,255–1,260 MHz, `boost` and `force-boost` 2,070, for every later launch of the process, when its first kernel is profiled in one pass (`--launch-count 1 --metrics gpc__cycles_elapsed.max`); with the default sections (10 passes) the clock stays 2,065, with no kernel profiled 2,070–2,071; while the profiled process lives, its children run at the held clock too (1,256–1,259); C++ and Python programs alike | spin kernel; torch | clk/K | |
| ncu 2026.3.1 lists `--clock-control` default `boost` | | | |
| With ncu 2026.3.1 the lock held through 100 replays of a 20-node graph and after 1 s host idle: boost 2,069.6 [2,068.5–2,070.7], base 1,259.1 [1,258.1–1,259.9] MHz | spin nodes | clk/K | `clock_check.cu` |
| Streaming kernel 2,063 MHz; with tcgen05.mma or mma.sync in its loop 1,960–1,962; with TMEM allocation only 2,061 | ~85 µs kernel | clk/K | |
| All 152 SMs at full tcgen05 rate (M128 N256 BF16): effective 1,939–1,952 MHz, 2.414–2.431 PF | runs of 1.05–10.5 ms | E, clk | |
| Same load for 2 s: in-kernel 1,876 MHz (0–0.1 s), 1,838 (0.1–0.6 s), then 1,768–1,799; 2,243 TFLOPS boost-locked, 2,253 unlocked; nvidia-smi 1,927–1,957 MHz, 1,370–1,400 W, reason 0x4 (SW power cap) | 100 ms windows | clk/K, smi | `clock_check.cu` |
| Same load base-locked: 1,259 [1,253–1,260] MHz for 2 s at 830 W, 1,567 TFLOPS; 128.0 cycles per MMA in all three modes | | clk | `clock_check.cu` |
| SM-internal cycle counts identical plain, boost-locked and base-locked (0–1 % spread over 5–9 repeats) | | clk | `mma_cost.cu`, `overlap.cu`, `handoff.cu` |
| Memory-bound kernels stay at 2,070 MHz at 1,160–1,330 W; large cuBLAS BF16 GEMMs settle at 1,430–1,550 MHz (power cap) | | smi | |

## 3. HBM bandwidth and parallelism

| Value | Condition | T | Probe |
|---|---|---|---|
| TMA reads 7.4–7.5 TB/s (1-D bulk copies of 16–32 KB; 8 KB: 7.4 alone, 6.7 with a consumer); tensor-map tiles (128 B × rows, 8 KB row pitch) 0–6 % lower at the free clock, up to 10 % base-locked (8 GiB); bulk base-locked the same for ≥ 16 KB copies on ≥ 2 GiB at 128 KB in flight | 1 CTA per SM, 96–128 KB in flight per SM, 2–8 GiB, L2 clean; two runs | K | `tma_sweep.cu` |
| Bytes in flight per SM: 32 KB 4.93–4.94, 64 KB 7.02–7.04, 96 KB 7.40–7.41, 128 KB 7.43–7.44, 192 KB 7.01 TB/s | 16 KB bulk copies, consumer reads; two runs | K | `tma_sweep.cu` |
| Copy size, TMA alone / with a 4-warp consumer handoff per tile / handoff base-locked: 1 KB 1.41 / 0.86 / 0.52; 2 KB 2.82–2.83 / 1.75 / 1.05; 4 KB 5.75–5.76 / 3.09 / 1.87; 8 KB 7.40 / 6.71–6.72 / 4.07; 16 KB 7.43–7.50 / 7.43–7.44 / 7.45; 32 KB 7.45–7.51 / 7.48–7.52 / 7.50 TB/s | bulk, 128 KB in flight per SM; two runs | K | `tma_sweep.cu` |
| One barrier phase per copy, one issuing thread: 9.0–9.7 copies per µs per SM with elect.sync issue, 12.6–13.1 from lane 0 at 1–2 KB copies (11.9 at 4 KB), ~160–230 SM cycles per copy, varying a few % with the loop's code; at 1 KB, 2 / 4 CTAs per SM 18–19 / 36–38 (4 CTAs: 23 at 2 KB, 12 at 4 KB, HBM-bound); base-locked 5.4–5.9 (elect.sync) and 7.5–8.1 (lane 0) | no consumer; four runs | K | `tma_sweep.cu` |
| 8 × 2 KB copies under one stage barrier (8 stages of 16 KB), one resident issuing CTA per SM, consumers touching one word per lane: 6.11–6.15 TB/s at 256 / 1,024 CTAs, 5.27–5.73 at 512 / 2,048 / 4,096 (best of 10); that probe's 16 KB copies 6.12–6.30 | 537 MB after a 512 MiB memset | E | `device_probe.cu` |
| Stream length, free clock / base-locked: 32 MiB 5.0–5.1 / 4.1; 128 MiB 6.7–6.8 / 6.0–6.2; 512 MiB 7.3 / 7.1–7.2; 2 GiB 7.4–7.5 / 7.5; 8 GiB 7.5 / 7.5 TB/s | bulk, 16 KB copies, 128 KB in flight, consumer reads; two runs | K | `tma_sweep.cu` |
| Tiles interleaved across CTAs vs one contiguous run per CTA: bulk equal at both clocks; tensor 4–5 % lower contiguous at 16 KB, equal at 4 KB | 2 GiB, consumer reads; two runs | K | `tma_sweep.cu` |
| Write-only 7.44 / 7.62 TB/s | 369 / 738 MB | J | |
| 7.4 MB 1.96–2.00; 35.7 MB 3.90–4.29; 151 MB 4.94–5.86; 610 MB 6.04–6.58; 1.8 GB 6.89–7.00 TB/s | 6-slot TMA ring after the zero-fill flush; ranges span with and without evict_first | K | |
| Holding each slot 800 ns longer costs ~20 % | TMA ring, 430 MB | K | |
| `__ldcs` int4 grid-stride over 1 GiB, launch shapes per SM: 1 CTA × 256 / 1 × 1,024 threads 1.40 / 4.88 TB/s; 2 × 1,024 6.79; 4 × 512 6.76; 8 × 512 6.83 | | E | `ldg_sweep.cu` |
| `__ldcs` float4 over 1 GiB, 1 / 2 / 4 / 8 CTAs of 1,024 threads per SM: 4.83–4.90 / 6.41–6.71 / 6.54–6.62 / 6.43–6.57 TB/s (three runs) | | E | `fma_and_read.cu` |
| One issuing thread per CTA: 2.18–2.19 TB/s with 128–192 KB in flight | 152 CTAs, small TMA boxes | E | |
| ncu "DRAM Throughput" 71.11 % for a measured 5.63 TB/s stream | 201 MB | N | |
| L2-resident: 64 MiB re-read 6.17 µs (~10.9 TB/s, computed); distinct buffers 64 KiB 1.17 µs … 128 MiB 24.57 µs | events around a graph of 50 read kernels, same buffer (L2 warm) vs distinct buffers | E | |

## 4. L2 state, hints, prefetch, TMA

| Value | Condition | T | Probe |
|---|---|---|---|
| Copy 3.54 dirty / 2.50 clean / 2.43 warm µs; read 3.10 / 2.30 / 2.24 | 4.72 MB | J/Jc/Jw | |
| 23.33 dirty / 18.51 clean µs (138 MB); 82.31 / 78.22 (554 MB) | row kernel | J/Jc | |
| 2 ms idle after the flush does not drain it (76.3 → 76.3 µs) | | J | |
| A read-only stream writes 3.27 MB to DRAM after a dirty flush, 256 B after a clean one | 537 MB, `--cache-control none` | N | |
| TMA evict_first 80.85 µs / none 91.60 / evict_last 92.08 | 537 MB, dirty flush | J | |
| TMA none 5.28 / evict_first 5.87 / evict_last 5.16 TB/s (with the row above: evict_first −10 to −12 % time) | 430 MB, dirty flush | J | |
| LDG nc / evict_first / .cs / .lu 5.70–5.72 TB/s: no difference | 201 MB | J | |
| 256-bit loads: 4.58 TB/s without a hint, 5.70 with evict_first | 201 MB | J | |
| L2 prefetch: 6.17 → 4.05 TB/s; 8 batches ahead 6.02 → 4.75; bulk prefetch ahead of TMA 82.24 → 105.87 µs | operand stream; 302 MB LDG; 537 MB | J | |
| TMA loads land 96–224 ns after per-thread 16-B loads | 6–152 CTAs | K | |
| LDG 2.22 µs vs bulk copy 3.31 µs | 1.18 MB, 64 KB chunks | J | |
| Stores: STG.128 2.02 µs, STG.256 2.05, bulk store 2.37 | 152 CTAs × 8 rows of 5.6 KB | J | |

## 5. Launch and fixed costs

| Value | Condition | T | Probe |
|---|---|---|---|
| Empty kernel 0.86–1.12 µs; 1.31–1.34 at grid 608 | one graph node, grid 1–288 | J | `fixed_costs.py` |
| Back to back, per launch: graph node 0.83–0.86 µs, eager 1.25–1.45 | 200 launches of a 1-warp timestamp kernel, events = in-kernel period | E/K | `launch_cost.cu` |
| 0.40–0.41 µs per node | graph of many empty 1-CTA nodes | E | |
| Under the ncu lock: 52.77–59.57 µs per eager launch or graph node, GPU idle in between (clock_check.cu: 51.6–109.5) | CUDA events around 200 launches or one 200-node graph replay, ÷ 200 | E/K | `launch_cost.cu`, `clock_check.cu` |
| Queued behind a ~50 ms blocker under the lock, empty kernel vs plain: eager +0.44 µs (boost) / +0.90 (base), graph node +3.24 / +3.25; with a 20k-cycle spin, boost: eager +0.45, graph node +1.81 | 200 launches | E/K | `launch_cost.cu` |
| PDL: 2 / 3 dependent empty kernels 2.75 / 3.94 → 2.37 / 3.46 µs; a kernel pair 3.71 → 3.33 | | J | |
| 1.41 µs plain, 1.38 cooperative, 1.73 with 222 KB smem + cooperative + TMEM alloc; a cooperative grid that cannot be co-resident is rejected (error 720, "too many blocks in cooperative launch") | 152 CTAs | J | |
| TMEM alloc 0.22 µs, dealloc 0.13 µs | | K | |
| Parameter fetch before the first address p50 320 ns; first TMA data 2.18–4.86 µs after entry (median 3.20) | | K | |
| Two 64-bit integer divides before the first load +0.35–0.59 µs; a conditional store compiled to a real branch +5–7 % | | J | |
| One 64-bit divide per copy in a TMA issue loop: 5.3 vs 12.7 copies per µs per SM | lane-0 issue, 1–4 KB copies, an earlier `tma_sweep.cu` loop | K | |
| One 32-bit divide-and-modulo per copy (tile coordinates) in a TMA issue loop: 6.2 vs 9.5 copies per µs per SM (0.96 vs 1.48 TB/s), ~+117 cycles per copy; base-locked 0.58 vs 0.89 TB/s | elect.sync issue, 1 KB tensor copies, no consumer, an earlier `tma_sweep.cu` loop | K | |

## 6. Latencies and arithmetic

| Value | Condition | T | Probe |
|---|---|---|---|
| Cold DRAM load p50 978 cycles; behind 8 in-flight loads per lane 3,408 | after the zero-fill flush | clk | |
| Each further dependent cold load +0.48–0.54 µs (152 × 128 and 48 × 128), +0.29–0.35 (one warp), +0.14–0.19 (warm L2) | | J | `fixed_costs.py` |
| L2 hit `ld.global.cg` 301 cycles; 294–375 (three runs) | | clk | `op_latency.py` |
| shfl 36, redux.max 34, bar.sync 50–63, ffma 23, expf 49–54 cycles (three runs; 1 × 256 threads gave 49.2 and 54.0) | 1 CTA of 32 threads; bar.sync 63 with 256; one thread times the chain, incl. ~19 cycles of loop | clk | `op_latency.py` |
| FFMA 71.5–72.0 TFLOPS (113.6–114.5 lane operations per clock per SM); 116.94 per clock in one SM; ÷ 32 for warp instructions (≈ 3.6) | all SMs; one SM | E; clk | `fma_and_read.cu`, `overlap.cu` |
| FP64 FMA 1.25–1.26 TFLOPS (1.99–2.00 per clock per SM; three runs) | | E | `fma_and_read.cu` |
| MUFU.EX2 31.96 lane operations per clock per SM (≈ 1 warp instruction) | 8 chains per thread, 8 warps | clk | `overlap.cu` |
| mma.sync m16n8k16 BF16 peak 605 TFLOPS; latency 20.4 cycles | | E; clk | `device_probe.cu` |
| cuBLAS BF16 8192³ 1,922 / 1,792 TFLOPS (bursts); 1,673–1,723 sustained 20 s | | E | |

## 7. tcgen05.mma (kind::f16, BF16 in, F32 accumulate, K = 16, M = 128 per CTA)

Cycles per MMA = slope from 64 to 320 queued MMAs on one accumulator; issue by elect.sync in a converged warp; one CTA
or one 2-CTA cluster on the GPU; identical plain, boost- and base-locked (`mma_cost.cu`).

| N | A smem, cg1 | A tmem, cg1 | A smem, cg2 | A tmem, cg2 | N/2 | Issue → mbarrier flip, cg1 smem / tmem; cg2 smem / tmem |
|---|---|---|---|---|---|---|
| 32 | 40.0 | 18.6 | 39.0 | 18.6 | 16 | 152 / 118; 186 / 152 |
| 64 | 48.0 | 32.0 | 43.0 | 32.0 | 32 | 168 / 134; 202 / 168 |
| 128 | 64.0 | 64.0 | 64.0 | 64.0 | 64 | 200 / 166; 234 / 200 |
| 256 | 128.0 | 128.0 | 128.0 | 128.0 | 128 | 264 / 230; 298 / 264 |

| Value | Condition | Probe |
|---|---|---|
| Fit max(N/2, shared-memory operand bytes per SM ÷ 128 B/clk), A 4 KB, B N × 32 B (cg1) or N × 16 B (cg2); within 3 cycles except A tmem N = 32 (18.6 vs 16). Latency fit 136 + N/2 (cg1, A smem), −34 A tmem, +34 cg2 | elect.sync issue | `mma_cost.cu` |
| Empty commit round trip 86 (cg1), 102–103 (cg2); 4 MMAs into an empty queue issue in 71 (A smem) / 63 (A tmem) cycles; alternating two accumulators changes nothing | | `mma_cost.cu` |
| `if (threadIdx.x == 0)` issue: 4 MMAs take 216 / 208 cycles (one ELECT loop per MMA, about 54 issue cycles each), N ≤ 64 runs at 57.08–59.09 cycles per MMA, latency 351–353 at N = 256 | | `mma_cost.cu` |
| Single-thread issue in other probes: 56.8 cycles per MMA for N 16–96, 64.1 at 128, 127.5 at 256; 64.4 (N ≤ 64) | M = 128 | |
| elect.sync 45.2 cycles per MMA (A smem) and 25.1 (A tmem) at N = 48; 108.3 with runtime descriptor math in the loop | M = 128 | |
| One tcgen05.commit per k-block: 53.9 → 64.9 cycles per MMA; two: 75.9 | | |
| TMEM: 128 lanes × 512 columns of 32 bits per SM; the probes allocate all 512 columns (`cta_group::2`: a warp of each CTA allocates and frees, CTA rank 0 issues); A in TMEM is written by `tcgen05.st` + `tcgen05.wait::st` before the fenced barrier | | `mma_cost.cu`, `overlap.cu` |
| 2.414–2.431 PF BF16 dense, 1-CTA or 2-CTA, N 128–256, runs of 1.05–10.5 ms; 2.237 PF pipelined 256 × 256 mainloop with TMA | 152 CTAs | |

### 7b. Every tcgen05.mma kind (`mma_cost_lowbit.cu`, `i8_probe.cu`)

Same method as above, M = 128 per CTA, K-major operands with 128B swizzle; every timed configuration first passed a
check against a double-precision host reference with the documented layouts and scale factors (640 of 640). Cycle
counts identical plain and base-locked; a replication on another node agreed within 1 % on every MMA-only row, and one
with an older issue loop differed by up to 4.6 % on issue-bound rows.

| Kind | K | Shared-memory B per row per MMA | SASS | Scale factors |
|---|---|---|---|---|
| tf32 | 8 | 32 | UTCHMMA | – |
| f16 (BF16) | 16 | 32 | UTCHMMA | – |
| f8f6f4: e4m3; e2m3, e3m2 (16 × 6 bit + 4 B pad); e2m1 (16 × 4 bit + 8 B pad) | 32 | 32 | UTCQMMA | – |
| mxf8f6f4 (block32) | 32 | 32 | UTCQMMA | ue8m0, 1 per row per MMA |
| mxf4 / mxf4nvf4 block32 | 64 | 32 | UTCOMMA | ue8m0, 2 |
| mxf4nvf4 block16 (NVFP4) | 64 | 32 | UTCOMMA.BLOCK16 | ue4m3, 4 |
| the same with K = 96 (instruction descriptor bit 31; absolute-LBO shared-memory descriptor, bit 52) | 96 | 48 | as K = 64 | 3 (block32), 6 (block16) |
| i8 | – | – | ptxas: "Feature '.kind::i8' not supported on .target 'sm_103a'" (also sm_100f); an sm_100a build: `cudaErrorNoKernelImageForDevice` | – |

| Value | Condition |
|---|---|
| Math-bound: N/2 cycles per MMA for every kind, so 256·K MAC per clock per SM (tf32 2,048; f16 4,096; f8f6f4 and mxf8f6f4 8,192; K = 64 16,384; K = 96 24,576). Scale type and block size do not change the cost | M = 128 |
| Fit max(N/2, shared-memory operand bytes per SM ÷ 128 B/clk, minimum issue time): all `cta_group::1` cells within 1.3 % except the issue-bound A-tmem N = 32 cells; `cta_group::2` shared-memory-bound cells sustain 117–120 B/clk (39 vs 36, 43 vs 40, 77 vs 72 cycles) | |
| Minimum issue time, A in TMEM at N = 32: 20.9–22.2 cycles (non-scaled; BF16 22.0 / 20.9 cg1 / cg2 on a repeat run, 19.5 / 18.0 in an intermediate probe revision), 23.2–24.4 (block-scaled); 4 MMAs into an empty queue issue in 86 / 78 cycles (A smem / tmem), 102–121 block-scaled | this loop; the BF16 loop above: 18.6 |
| Issue → mbarrier flip, `cta_group::1`, A smem: 144–146 + N/2 (f16, tf32, f8f6f4; two probe revisions), 151–153 + N/2 (block-scaled K ≤ 64), 169–173 + N/2 (K = 96); A tmem 30–50 less, `cta_group::2` 30–35 more | one MMA into an empty queue; the leaner §7 loop gave 136 + N/2 for BF16 |
| A in tmem accepted and correct for every kind, block-scaled and K = 96 included; K ≤ 64 at N = 64: 48 → 32 cycles, N = 32: 40 → 22–23; K = 96 `cta_group::1`: 60 / 72 / 96 / 144 (A smem) → 23.9–24.4 / 32 / 64 / 128 at N = 32 / 64 / 128 / 256 | |
| K = 96 vs K = 64: same N/2 cycles for 1.5× the work; with A in smem on `cta_group::1` bound by its 48 B rows at every N (1.33× K = 64 at N = 256); full rate with `cta_group::2` at N = 256 or A in tmem at N ≥ 64 | |
| Scale factors by `tcgen05.cp.32x128b.warpx4` (512 B) per stage into one tmem region, then the stage's MMAs: each copy costs 8 shared-memory cycles (twice its bytes); max(N/2, (operand bytes + 2 × scale bytes) ÷ 128) predicts 27 of 28 `cta_group::1` A-smem cells within 1.2 %; copies to columns no MMA reads cost the same (the cost is the copy traffic) | copies per stage of 8 MMAs: mxf8f6f4 2 + 2, block32 K = 64 4 + 4, block16 K = 64 8 + 8, block32 K = 96 6 + 6, block16 K = 96 12 + 12 (SFB doubles at N = 256) |
| At N = 256 the copies add, in cycles per MMA: nothing for mxf8f6f4 and block32 K = 64; block32 K = 96 +3 % with `cta_group::2` and A in smem (128 → 132), nothing with A in tmem, +12.5 % with `cta_group::1` and A in smem (144 → 162); NVFP4 block16 K = 64 +2.5 % (`cta_group::2`, A smem, 131.2) and +7.5 % (`cta_group::1`, A smem, 137.6); block16 K = 96 +12 % with A in tmem (143.4–143.8), +17 % with `cta_group::2` and A in smem (150), +25 % with `cta_group::1` and A in smem (180) | |

Full GPU, 152 SMs, N = 256, A in shared memory, 1 s runs (5 s runs of the two heaviest kinds in the base-lock notes
below), 76 2-CTA clusters for `cta_group::2`:

| Kind | TFLOPS base-locked | In-kernel MHz, base | TFLOPS free clock | In-kernel MHz, free |
|---|---|---|---|---|
| tf32 | 782 | 1,259 | 1,152–1,166 | 1,864–1,916 |
| bf16 | 1,564 | 1,258–1,259 | 2,170–2,248 | 1,749–1,806 |
| f8f6f4 e4m3 / mxf8f6f4 | 3,128 | 1,259 | 3,841–4,132 / 3,745–4,047 | 1,511–1,660 |
| f8f6f4 e2m3, e3m2 / e2m1 | 3,128–3,129 | 1,259 | 4,042–4,341 / 4,315–4,473 | 1,625–1,797 |
| K = 64 FP4 kinds | 6,257 | 1,259 | 8,081–8,859 | 1,625–1,779 |
| K = 96 FP4 kinds, `cta_group::2` | 9,364–9,384 | 1,255–1,259 | 10,802–11,659 | 1,446–1,561 |
| K = 96 FP4 kinds, `cta_group::1` | 8,323–8,326 | 1,256–1,257 | 10,242–11,103 | 1,546–1,673 |

Base-locked: every ncu process printed `1 pass`, clock event reasons 0x0, 575–1,116 W, at most 66 °C, measured ÷ (152 ×
1,260 MHz × FLOP per MMA ÷ measured cycles) = 0.995–0.997 in 1 s runs (a 5 s block16 K = 96 `cta_group::2` run: 9,358
TFLOPS, 0.994); no base-clock drop on three nodes. Free clock: every run at the 1,400 W cap (reason 0x4), the clock
settling by kind and data.

## 8. Work beside a full-rate tcgen05 stream (one SM; `overlap.cu`, `overlap2.cu`)

MMA warp 0 at N = 256, 128.1 cycles per MMA alone; workers in warps 4–11 (two per sub-partition); each work alone
takes as long as the MMA stream alone.

| Work | Alone, per SM | Work × | MMA × | Together ÷ max / ÷ sum |
|---|---|---|---|---|
| FFMA, 8 chains | 116.94 per clock | 1.000 | 1.976 | 1.976 / 0.998 |
| MUFU.EX2, 8 chains | 31.96 per clock | 1.085 | 1.000 | 1.080 / 0.541 |
| int4→bf16x2 dequant, ~11 instructions per word | 9.52 words per clock | 1.046 | 1.023 | 1.044 / 0.523 |
| tcgen05.ld 32x32b.x32 + wait::ld | 241 B per clock | 1.079 | 1.000 | 1.079 / 0.539 |

| Value | Probe |
|---|---|
| FFMA-saturated warps (FFMA rates in lane operations per clock per SM), by placement: none on the MMA warp's sub-partition (6 or 9 warps on the other three, 75–85 FFMA/clk/SM) ×1.000; 1 or 2 there (alone, or 1–2 per sub-partition everywhere; 20.5–99.8 FFMA/clk/SM) ×1.058–1.107; 3 on every sub-partition (113.7 FFMA/clk/SM) ×1.986, as for 2 per sub-partition of overlap.cu's denser loop (116.94) ×1.976; that sub-partition's FFMA issue 0.64 → 0.78 → 0.89 warp-instructions per clock. At ×1.986 the MMA warp spends 1.02 M cycles in its issue loop vs 0.50 M alone. With two FFMA warps per sub-partition, queuing 128 MMAs before the workers start: ×1.107 → ×1.108 | `overlap2.cu` |
| Two warps per sub-partition of IMAD, HFMA2.BF16, 2-chain FFMA or LOP3/SHF: MMA ×1.002–1.016. Issue-bound MMA (N = 64, A tmem, 45.10 cycles per MMA): ×1.711 with FFMA warps on its sub-partition, ×1.000 without | `overlap2.cu` |

## 9. Synchronization

| Value | Condition | T | Probe |
|---|---|---|---|
| Round trip warp ↔ warp (A → B on one ID, B → A on a second), alone / with MMA + TMA traffic: named `bar.arrive`/`bar.sync` 187 / 192.3; mbarrier, lane 0 arrives 274 / 282; every thread arrives 289 / 297.4 cycles | one CTA, 2 handoffs per round trip | clk | `handoff.cu` |
| Same, warpgroup ↔ warpgroup: 208 / 212.5; 310 / 315; 315 / 324.3 cycles. Per handoff (half a round trip): named 94–106, mbarrier 137–162; the traffic adds ≤ 3 % | background 128.0–128.1 cycles per MMA, TMA 83.5–85.1 B/clk | clk | `handoff.cu` |
| GPU-scope atomic chain: relaxed 841, acq_rel 1,580 cycles (1 CTA); 1,288 / 1,515 (152 CTAs on 16 words) | | clk | `op_latency.py` |
| Cluster barrier, different work per arm: remote stores by non-leaders + release/acquire barrier 892–918 / 1,175–1,184 / 1,325–1,358 cycles (sizes 2 / 8 / 16); the same stores + `fence.acq_rel.cluster` + relaxed barrier 915–941 / 1,203–1,216 / 1,342–1,385; bare relaxed rendezvous 457–467 / 487–502 / 496–520 (two runs, two nodes) | median over CTAs | clk | `cluster_sync_latency.py` |
| Exchange via st.async + mbarrier 266 / 391 cycles; via st.shared::cluster + barrier.cluster 1,000 / 1,097 | 2 / 8 CTAs | clk | |
| Grid barrier, last arrival to last release: relaxed 704 ns, release/acquire 960 ns (median); SM ping-pong round trip relaxed 1,452–1,678, release/acquire 2,812–3,087 cycles | 152 CTAs, one per SM | K/clk | `cross_sm_sync.cu` |
| membar.gl after the last stores 1,126–1,456 cycles (kernel 2.05 → 2.90 µs) | | clk/J | |
| `fence.proxy.async.shared::cta` by every consumer lane before releasing a slot: 875.6 vs 874.5 µs summed over workloads (~0.1 %) | | J | |

## 10. Residency, clusters, placement

| Value | Condition | T | Probe |
|---|---|---|---|
| Co-resident clusters of size 1 / 2 / 4 / 8 / 16: 152 / 76 / 36 / 15 / 7 (1 CTA/SM); 304 / 152 / 74 / 36 / 14 (2 CTAs/SM) | `cudaOccupancyMaxActiveClusters` | | `cluster_occupancy.cu` |
| Clusters of 8 or 4 placed on 148 SMs, clusters of 2 on 152; no two CTAs of a cluster share an SM | | %smid | |
| Second wave of clusters +4.43 µs on a 6.28 µs kernel | | J | |
| One CTA past a wave: 152 → 153 CTAs 2.90 → 3.03 µs (+4.5 %); 608 → 609 5.00 → 5.90 | | J | |
| 55 registers cap residency at 9 CTAs/SM: a 9 % larger size took 4.91 vs 3.88 µs | | J | |
| ≥ 100 KB dynamic shared memory per CTA on an LDG stream: 5.80 → 4.37 TB/s; ≤ 96 KB no change | | J | |
| Per-SM speed is persistent (correlation 0.88 between runs); dynamic work queue 7.05–7.11 vs static split 6.72–6.73 TB/s | | K | |

## 11. Layouts (`layout_probe.cu`; TMA rows `tma_sweep.cu`)

One CTA (or one 2-CTA cluster) for the MMA, tensor-memory, tcgen05.ld and staging rows; their cycle counts were
identical plain and base-locked, except 32x32b (412–416). Every check below passed; a failed check stops the
timing of its row and the probe exits 1.

| Value | Condition | T | Probe |
|---|---|---|---|
| All eight canonical operand layouts compute D = A B^T exactly with A alone, B alone, and both in the layout; a control that swaps the descriptors of K steps 0 and 1 of A alone fails every time; cycles per MMA 48 / 64 / 128 at N = 64 / 128 / 256 for each | kind::f16 BF16, M = 128, cta_group::1, A and B in shared memory, K = 64 in 4 MMAs, small integers; the other operand in the K-major 128B reference layout | clk | `layout_probe.cu` |
| Strides that worked (K = 64 operands): K-major none LBO 128 (next core matrix along K), SBO 1,024; K-major 32B / 64B / 128B LBO unused, SBO 256 / 512 / 1,024; MN-major none LBO 128 (next 8 K), SBO 1,024 (next 8 M or N); MN-major 32B / 64B / 128B LBO 2,048 / 4,096 / 8,192 (next 16 / 32 / 64 M or N values), SBO 256 / 512 / 1,024 (next 8 K) | the first assignment tried passed for every layout | | `layout_probe.cu` |
| Accumulator placement: M = 128 cg1 lane m = row m, column n = n; M = 64 cg1 at lane 0: rows 16q..16q+15 in lanes 32q..32q+15, at lane 16: in lanes 32q+16..32q+31, the other half of each 32-lane group not written; M = 256 cg2: CTA r rows 128r..128r+127 in lanes 0-127; M = 128 cg2: CTA r rows 64r..64r+63, lanes 0-63 the first N/2 columns and lanes 64-127 the rest, both in columns 0..N/2-1 (N = 64, 128, 256) | dense kind::f16, D[m][n] = 512 m + n, every element found exactly once | | `layout_probe.cu` |
| tcgen05.ld maps, relative to the addressed lane and column (t = thread, i = register): 32x32b row t, column i; 16x64b row t/4 + 8 (t%2), column 2i + (t/2)%2; 16x128b row t/4 + 8 (i%2), column t%4 + 4 (i/2); 16x256b row t/4 + 8 ((i/2)%2), column 2 (t%4) + i%2 + 8 (i/4); 16x32bx2 (split-off 64) row t%16, column i + 64 (t/16) | every register of every thread of 4 warps at column 0, 16-lane shapes at lane offsets 0 and 16 | | `layout_probe.cu` |
| tcgen05.ld, 4 warps reading 128 × 256 F32, each instruction waited (slowest warp, median of 9): 32x32b.x64 412–416 cycles (315–318 B per clock), 16x64b.x64 646 (203), 16x128b.x32 700 (187), 16x256b.x16 980 (134), 16x32bx2.x64 745 (176) | 64 registers per instruction | clk | `layout_probe.cu` |
| Epilogue staging, 4 warps × 1,024 16-B `STS.128` from 32x32b registers, issued / with a read that waits for them: row-major 512-B rows 2,741 / 4,330 cycles (85.7 / 135 per store per warp); 528-B rows 434 / 640 (13.6 / 20.0); 128B-swizzled 64-column blocks 434 / 640; TMA store of the swizzled blocks (SWIZZLE_128B, 128 B × 128 boxes) and of the row-major tile (SWIZZLE_NONE, one 512 B × 128 box) correct | 128 × 256 16-bit tile; placement checked on the host from a shared-memory dump | clk | `layout_probe.cu` |
| TMA box width (8 KB tiles; box width = swizzle span, or no swizzle), TMA alone: 128 / 64 / 32-B rows 7.23–7.43 / 6.41–6.42 / 4.82–4.93 TB/s interleaved across CTAs, 7.32–7.34 / 6.84–6.87 / 6.37–6.40 contiguous per CTA; with consumers 6.86–6.94 interleaved, 6.65–6.90 contiguous; base-locked, TMA alone 7.20–7.25 / 7.17–7.25 / 5.99–6.07 interleaved, 7.14–7.16 / 7.06–7.10 / 5.99–6.07 contiguous, with consumers 4.19–4.23; at equal width the swizzle mode moved the median by ≤ 3 % | tensor form, 8,192-B source rows, L2 promotion 256 B, 128 KB in flight per SM, 2 GiB; base-locked runs on another node; two runs | K | `tma_sweep.cu` |

## 12. Scripts

Build with `-gencode arch=compute_103a,code=sm_103a` on B300 / GB300 and `compute_100a,code=sm_100a` on B200 / GB200
(plain `-arch=` also embeds generic PTX that rejects tcgen05); the Python drivers pick the target from the device.
`./lock.sh base ./prog` holds the base clock for the whole process of any program; a boost hold does not survive the
power cap under full tensor load (§2). Per-clock columns of `fma_and_read.cu` and `ldg_sweep.cu` are normalized to the
maximum SM clock (2,070 MHz); the clock under load can be lower. `mma_cost_lowbit.cu` skips the K = 96 kinds unless an
sm_103a build runs on an sm_103 GPU.

| Script | Produced |
|---|---|
| `clock_check.cu`, `launch_cost.cu` (+ `micro.cuh`, `lock.sh`) | §2 lock and clock rows; §5 launch rows |
| `tma_sweep.cu` | §3 TMA rows, §11 box width and swizzle; `recorded/tma_sweep.out`, `tma_sweep_base.out` |
| `layout_probe.cu` | §11 layouts; `recorded/layout_probe.out`, `layout_probe_base.out` |
| `mma_cost.cu` | §7 |
| `mma_cost_lowbit.cu`, `i8_probe.cu` | §7b, every kind; `recorded/mma_cost_lowbit_sweep.out`, `_peak.out`, `i8_probe.out` |
| `overlap.cu`, `overlap2.cu` | §8 |
| `handoff.cu` | §9 handoff rows |
| `device_probe.cu` | §1 device rows; §3 batched TMA row; §6 mma.sync peak |
| `ldg_sweep.cu`, `fma_and_read.cu` | §3 `__ldcs` rows; §6 FFMA, FP64 |
| `cluster_occupancy.cu` | §10 1 CTA/SM occupancy row |
| `op_latency.py` + `.cu`; `cluster_sync_latency.py` + `.cu` | §6 per-op cycles, §9 atomics and cluster barrier rows |
| `cross_sm_sync.cu` | §9 grid barrier and ping-pong |
| `fixed_costs.py` + `.cu` | §5 empty kernel by grid; §6 dependent cold loads |

`recorded/` holds each probe's GB300 output. `clock_check.cu` (sampler bound), `cross_sm_sync.cu` (cooperative launches)
and `device_probe.cu` (consumer proxy fence) were fixed after their recorded runs; their headers say what changed.
`ldg_sweep.cu`, `fma_and_read.cu` and the Python drivers were later changed to query the SM count, clock and build
target, and to check launches. Reruns on other GB300 nodes reproduced the recorded bandwidths and per-op cycles to a
few percent; the rows above give the ranges where they differ (LDG at 2 CTAs per SM, L2 hit, expf, atomics, the empty
kernel; relaxed atomic over 152 CTAs 1,164–1,288 cycles, warm 1-CTA empty kernel 0.64–0.93 µs). `fma_and_read.out` and
`cluster_sync_latency.out` are from the corrected probes.
