# SM90 kernel-level profiling and microbenchmarks: calibration, discriminating experiments, causal injection, ptxas traps

**When to read this file:** to write a Hopper microbenchmark, profile a kernel ("which role / phase does the time go to"), decide whether a change's gain is real, or recalibrate the number tables after a machine / driver change.
Scope is single kernels and kernel chains; online-engine nsys and step breakdown → `engine-profiling` §1–§4. CPU-only SASS and PDL checks are in `tools/` (see `tools/README.md`).

On a new machine or driver, run §1 first. Record the results with date, GPU, driver, CUDA, power cap and method in your own number table (model it on `reference/measured.md`).

## 1. Calibration (about one hour)
1. **HBM read ceiling, one reading per stream size and power state.** Use a kernel that only does contiguous TMA / cp.async.bulk reads and discards the data, with all SMs busy and random data. Sweep stream size 80 MB / 330 MB / several GB (small streams have a ~0.5 µs ramp-up). Record power at the same time and keep "below the power limit" and "at the power limit" readings separate. Then measure scattered gather with the real access shape (index-driven 128 B rows), one reading each for 2–6 tiles in flight.
2. **Tensor throughput, two kinds:** (a) pure MMA with operands resident in registers / smem (instruction ceiling); (b) a library GEMM on random data with real shapes, clocks unlocked, under the real power cap. Use (b) for estimates.
3. **MUFU:** EX2 throughput per SM per clock, once alone and once with the tensor cores running at full rate (fp32 accumulate) alongside. Record it per clock and scale by the effective clock.
4. **L2 effective capacity:** read a buffer of size S twice and plot second-pass bandwidth against S; the knee is what L2 actually retains (32–40 MB on H200). Flush L2 by reading, not by writing.
5. **Per-SM feed, at least three load levels:** 1 CTA / SM, moving data **resident in L2** into smem / registers with TMA and with LDG, one reading each at 8 / 36 / 108 / 132 CTAs, with and without cluster multicast; then add per-slot timestamps in the real kernel. When the per-SM rate drops as CTA count grows, first check whether the whole-GPU total is already at HBM bandwidth (it is for cold data at 64–96 CTAs) before concluding that the per-SM port is narrow.
6. **Launch and dependency latency:** empty kernel; empty-kernel chain with PDL on / off; CUDA graph replay of that chain; cross-stream event join inside a graph; predecessor without smem and successor needing smem, with predecessor carveout on / off.
7. **Power and clock:** run the GEMM from 2(b) for ≥ 10 s while sampling NVML power, SM clock and throttle-reason bits; repeat at 2–3 power caps (`nvidia-smi -pl`). Record idle, spin-wait and full-load power. Cross-check the NVML clock against the nsys GPC clock (heavy kernels ~0.88×, light segments ~1.0). Time one memory-bound copy at 2–3 locked clocks (e.g. 1,830 / 1,500 / 1,200 MHz) to find where memory floors start scaling with the SM clock.
8. **NVLink** (multi-GPU): per-GPU ingress ceiling (count NVLink bytes only); multicast write 64 KB–16 MB; one-hop latency of a 4 B flag; single-source vs 8-source multicast; full-row vs scattered writes; write-ack round trip, sys fence, release / acquire one-way; all-reduce / all-gather / reduce-scatter at the target GPU count across message sizes. 4-GPU thresholds do not carry over to 8.

## 2. Discriminating experiments and causal injection: find out what is contended before changing the structure
- **Register-file write-back contention test** (case 1): one WG runs N = 128 RS-wgmma (fp32 accumulate), another WG runs the instruction stream under test; measure how much the stream under test slows down. Then three controls:
  - swap `.f32.bf16.bf16` for `.f16.f16.f16` (inputs and accumulator change together, halving the accumulator registers; BF16 wgmma supports only f32 accumulate): most of the loss disappears (×1.05–1.31) → it is the accumulator write-back;
  - scale-d = 0 (accumulator not read): almost unchanged → not accumulator reads;
  - RS → SS: unchanged → not A-register reads.
  Then tabulate the factor per instruction: predicate-only writes ×1.15, LOP3 / IMAD / FFMA ×1.9–2.0, writing 2 registers ×3.3, MUFU.EX2 ×1.27–1.40. Also measure the MMA side with real dequant in another warp (RS-wgmma slowed ×1.24 at N = 24, ×1.02 at N = 128; SS-wgmma ≤ ×1.08).
- **Combined throughput (CT):** sum over streams of (co-run rate ÷ solo rate). 1 = fully serial (times add), 2 = fully parallel. Example: two streams slowed 1.65× and 1.24× when co-running give CT = 1/1.65 + 1/1.24 ≈ 1.41. Do not estimate with max().
- **Read-only / compute-only / move-only control variants:** from the same kernel, remove the compute (zero-compute read stream), remove memory traffic (smem-resident compute only), or remove W or x, and time each.
  - Main loop ≫ max(variants): overlap is incomplete.
  - One variant ≈ full time: that is the bottleneck.
  - Two variants each ≈ full time (e.g. read-only 57, compute-only 58.5, together 64 µs): measure the gain of changing one side paired on the whole kernel; do not scale it from that side's time.
- **In-kernel stall injection (causal profile):**
  - Insert a device-configurable `spin(N)` into one warp role or phase. Keep the config in device memory so **one CUDA graph sweeps all injection amounts** without recompiling.
  - Slope = extra kernel cycles per injected cycle = exposed fraction of that segment: ~1 critical, ~0 hidden.
  - **Lock clocks below the throttle point:** heavy kernels at 1,200 MHz (~460 W, no throttling); light kernels such as communication (≤ 205 W) can use 1,500. Verify with telemetry after locking: on a heavy GEMM, `-lgc 1500` actually gives only 1,380–1,395 MHz.
  - The response is nonlinear: delaying only one WG costs 2.2–2.6× the injected amount (WG phase relationship accounts for ~20 %). Fit it; do not assume linearity.
  - Negative slopes occur: a communication kernel that starts polling 1 µs later finishes 1 µs earlier (slope −0.29 at that point).
  - **Injection points right after a polling loop amplify the slope 2–8×** (one-shot 2.0, two-shot 3.1, all-gather 2.9 / 8.2, all-gather + norm 2.1 / 4.1). The polling loop has no reconvergence point (no BSSY / BSYNC), so divergent lanes spin serially. Count such points as 1.0.
  - Injecting only on rank 0 gives slopes of only 0.2–0.8 for the segment after the wait. In multi-GPU kernels inject on all ranks together.

## 3. Timing and timestamps
- Per-CTA timestamps: `%globaltimer` granularity is 32–256 ns depending on the environment (256 ns seen under graph replay); average over 30–40 runs, or map per-CTA `clock64`. NVML energy updates every ~100 ms and the clock is sampled every ~50 ms; use only aggregates over ≥ 10 s.
- A `clock64` / `%clock` (CS2R) read is itself a ptxas scheduling barrier; where you put it changes performance (~1 % measured). Keep timestamps outside loops.
- A clock read right after `bar.sync` is not ordered by it (BAR.SYNC.DEFER_BLOCKING), so the timestamp executes early. Make the timestamp depend on data read after the barrier.
- ncu:
  - Default is `--clock-control base`, ~1.36 GHz on H200 (1.30–1.47 across runs; boost 1.98). Use `--clock-control none` for real clocks and `--cache-control all` for cold L2.
  - Judge prefill / long-kernel changes by locked-clock cycles (`gpc__cycles_elapsed.max`).
  - ncu has no counter for register-file write ports / bank conflicts (5,540 metrics checked).
- Cold L2: flush by reading a buffer larger than L2, not by writing (dirty lines add ~5 µs to a read-bandwidth kernel). `zero_()` is a write flush.
- Power-limit accounting: single-GPU back-to-back runs hit 700 W. To mimic real-load power, insert `torch.cuda._sleep` after each call and subtract the idle time, or use locked-clock cycle counts. State the accounting in the report.
- **Verifying a PDL gain:** first check in SASS whether there are reads before the wait that can move earlier (if not, only launch latency is saved); then measure "successor start − predecessor end" in nsys. In a single-GPU constructed test the successor starts only 0.05–0.16 µs before the predecessor ends; serving nsys medians at 4 / 16 / 32 concurrent requests were 1.12 late, 0.06 early, 0.16 µs late. So kernel time is essentially the real cost.

## 4. Microbenchmark conditions differ from serving load (case 27)
- **Clock:** heavy kernels at 16–32 concurrent requests in serving run at 1,360–1,660 MHz (69–84 % of max). Single-GPU microbenchmarks at low duty cycle run closer to max, while sustained replays of heavy kernels hit the power limit. Load all 8 GPUs at once, or add background load to pull the clock to 1,450–1,550 MHz, and attach the clock at the time to every µs figure.
- **Single-GPU back-to-back power state differs from real load:** a zero-compute 134 MB read kernel alone draws 640 W; o_proj (M ≥ 64) 693–697 W with the clock down to 1.35–1.8 GHz; the same kind of step under real load 678–684 W at 1.875–1.965 GHz. At the power limit, deleting instructions shows up as a higher clock instead (case 9).
- **Use real data:**
  - rotate weights across 16 layers so each read hits cold HBM; use real checkpoint weights or random data, not zeros / ones (with full-rate wgmma, all-zero operands cut energy per instruction by 57…59 %; ones draw 140–180 W less than random);
  - all-zero data is also compressed 4× by inline compression and runs 31 % faster; real BF16 weights do not compress;
  - for MoE, use routing recorded from serving (the forward pass with the median active-expert count). Synthetic, independently sampled, heavy-tailed routing gives hot experts 100+ tokens and adds a ~18 µs compute-bound segment at 256 tokens per call that does not exist with real routing.
- **Stand-ins:** using `torch.topk` as a stand-in for the router lengthens the branch and measures the overlap gain as 0; two kernels measured separately in unit tests do not show their contention when running concurrently (case 24).
- **GPU count:** push all-reduce is 1.26–1.61× faster on 4 GPUs than on 8 (each rank receives the other W−1 copies). Accept threshold conclusions only at the target GPU count.

## 5. ptxas fools microbenchmarks
- Results collected by an empty asm: ptxas deletes the computation. Collect with an STS under a predicate that is false at runtime, or feed the result into a real wgmma.
- `if (flag) use(x)`: LLVM sinks the whole computation into the branch that never executes.
- Constant operands get folded: an IMAD at 1.28 IPC (impossible) was once measured, and conclusions built on it are void. Give each chain its own registers and runtime data.
- The same register used as several operands: ptxas reorders to exploit the reuse cache.
- Literal 0 for scale-d: ptxas deletes the overwritten wgmma. Use a register that is 0 at runtime.
- Accumulator read once and not live: the HGMMA is deleted. Keep at least one live output.
- Constants in A registers: ptxas rematerializes the immediates before every HGMMA and inserts `WARPGROUP.DEPBAR`, slowing the "compute-only" variant.
- HMUL2.BF16: ptxas turns half of them into HFMA2.MMA; check the SASS.
- Running "compute-only" on uninitialized smem is slower (SS M = 216: 18.0 vs 12.9 µs with real data).
- When both streams issue at > 0.5 IPC, what you see is greedy scheduling, not resource contention (at FFMA ≥ 0.6 IPC other warps on the same SMSP starve).
- **Microbenchmark and full kernel can disagree in sign** (case 18):
  - A one-line change elsewhere in the source (even a semantics-preserving one) can shift ptxas scheduling by ±5 %. One variant was −5…−8 % in the microbenchmark and +5.3…+5.9 % in the full kernel.
  - Make each variant its own `__global__` template instance and compare within one source version (differences ≤ 0.1 %).
  - Re-measure any conclusion within ±7 % paired on the real kernel. Effects of order ×1.9–2.0 are not affected.

- A silent register-reassignment miscompile was hit in two attention kernels, deterministically on every sliding-window batch of 4–15 (no minimal reproducer; ptxas version not recorded): loop-invariant wgmma A-fragment registers were reused for a value computed inside the loop; keeping that operand in smem avoided it (case 12).

## 6. SASS checklist (every Hopper kernel change)
Tools (CPU only, see `tools/README.md`): `tools/kcheck.py` (compiles the cubins with NVRTC exactly as your loader does), `tools/sasscmp.py` / `fcmp.py` / `opseq.py` / `rcmp.py` (per-kernel diff of normalized SASS and resources), `tools/pdlcheck.py` (global reads before the wait, trigger position).
- `nvcc -Xptxas -v` (same version as the NVRTC the engine runs with), or NVRTC with `--ptxas-options=-v` and read the program log: C7510–C7520 (wgmma serialized), spills, register count.
- The number of wgmma → `WARPGROUP.DEPBAR` pairs matches the commit / wait calls in the source.
- R2UR before each HGMMA (descriptor not in a uniform register); compare R2UR count per hot-loop iteration with the baseline (27–120 extra in a codegen cliff). `.L2::cache_hint` adds 2 R2UR per copy; a `__noinline__` callee with a large stack frame pushes uniform values into vector registers.
- PDL kernels: any global read / bulk copy / atomic before the first `griddepcontrol.wait` (ACQBULK), especially `.nc` reads; whether a load meant as prefetch still sits before ACQBULK; whether the PREEXIT (trigger) position moved. The scan goes in program order and can miss early reads inside branches; inspect suspicious spots by hand.
- setmaxnreg kernels: role branches on a value ptxas can prove warp-uniform (e.g. `__shfl_sync(~0u, threadIdx.x >> 7, 0)`), and no spill in the consumer path (case 28).
- Hot-loop signature: is the instruction sequence, after register renaming, identical to the previous version? If not, treat it as "schedule changed" and measure it separately.
- LDL / STL inside the stage loop; the instruction count at the head of each stage iteration (an epilogue change once took it 90 → 143).
- Compare the hot-loop signature even when a change touches only cold paths (dead code, counters, branches). Move counters, timestamps and releases out of the loop. To keep the original variant, compile two copies with a `#define` macro (template parameters / inline helpers still change the SASS).
- Observed SASS behavior worth knowing:
  - `mbarrier.arrive` (default `.release.cta`) does not wait for in-flight LDGs, so LDGs do not stall it;
  - LDGSTS holds its address registers until the LSU takes them: compute all addresses first.
- Compiler tricks:
  - nvcc recomputes gather addresses after each stage's empty-wait; compute them once per item and pin them with `mov.b64` inline asm (+2.2 %).
  - For SwiGLU, compute all elements first, then write back under a predicate; do not put inline asm inside an `if` (SASS 8,568 → 6,240 instructions).
