# H200 measured-number tables

**When to read this file:** to estimate what a kernel can reach on H200 / H100, to compute a kernel lower bound, or to look up the conditions behind a number that disagrees with a rule in `SKILL.md`. How each number came about is in `cases.md`; how to measure it is in `reference/microbench.md`.

Snapshot: 8×H200 SXM 141 GB, single node with NVSwitch, 700 W power cap, driver 580, CUDA 13.0, ptxas 12.4 / 13.0, ncu 2025.3.1. H100 SXM has the same compute side; its HBM3 differs, so re-measure memory numbers.
Every value is a direct measurement unless its row says **estimated** (derived, fitted or modeled from measurements) or **unconfirmed** (only a second-hand claim was found, no raw data). When one item has several numbers, each condition gets its own entry; numbers are never averaged together.

## Contents
1. Single-GPU ceilings (HBM, tensor, MUFU, L2, per-SM feed, TMA, clocks)
2. Residency / registers / clusters
3. Power and clock (700 W cap)
4. NVLink / NVSwitch
5. Synchronization / launch latency
6. Compile cost

## 1. Single-GPU ceilings

| Resource | Datasheet | Measured | Conditions / notes |
|---|---|---|---|
| HBM read, bulk-copy ring | 4.8 TB/s | 330 MB: 4.62–4.72 TB/s; 80 MB: ~4.46 | Zero compute; small streams have a ~0.5 µs ramp-up. No power reading was recorded in the same run. Plain LDG under the same conditions: 4.14. |
| HBM read, 8 GiB Triton grid-stride | – | Below the power limit: 4.63 (604–640 W); at the power limit: 4.53 (692–703 W) | Two power states of the same test. |
| HBM read, TMA vs LDG | – | TMA 4.53–4.60 (typical 4.595), LDG 4.52–4.55 TB/s | Zero-compute read stream, same-GPU comparison, power not recorded in the same run. Use ~4.5 for estimates. |
| HBM read, 400 MB read including launch | – | ~4.45 TB/s | 414 MB of weights, contiguous cp.async.bulk, L2 flushed cold by reading; flushing by writing makes the same test ~5 % slower. |
| HBM, D2D copy | – | 2.77 TB/s (read + write) | Same-GPU `cudaMemcpy` D2D. |
| HBM, scattered gather | – | 4.08 / 4.23 / 4.29 TB/s | cp.async with 3 / 4 / 5+ tiles in flight. |
| Memory-bound floor vs SM clock | – | Same-bytes torch copy (M = 4096): 98 / 99 / 125 µs at 1,830 / 1,500 / 1,200 MHz | Flat above ~1.5 GHz, then scales with the SM clock (~2.7–2.8 KB per clock), probably because L2 and the crossbar share the SM clock domain (a proposed explanation, not established). State the clock with every floor. |
| Paged KV cp.async gather (per SM) | – | 1 / 2 / 4 / 8 warps ≈ 9 / 30 / 55 / 60 KB/µs | Rate grows with the number of issuing warps; a few dedicated loader warps are slow. Applies to cp.async only. |
| Small TMAs interleaved with a large stream | – | 2 / 8 / 16 TMAs of ~1 KB per 35 KB stage: 4.45–4.65 / 4.16–4.33 / 3.61 TB/s | Baseline 4.62–4.72; the same small copies issued with cp.async from a separate warp: 4.49. |
| BF16 tensor, pure MMA | 989 TF/s | 809–830 TF/s (use 815) | Operands resident in registers / smem, no memory traffic. |
| BF16 GEMM, real operands | – | 650–695 TF/s | Random or real weights (real checkpoint 678–679, same as random), cuBLAS; ~680 at 700 W. |
| FP8 tensor, pure / real | 1,979 TF/s | 1,637–1,683 / 1,171–1,220 TF/s | |
| MUFU.EX2 | 16 results / clock / SM | 0.124 warp instructions per clock per SMSP = ~2,100 exp per clock per GPU | Scale by the effective clock: ~3.8e12 exp/s corresponds to ~1.81 GHz, ~3.0e12 at the ~1.42 GHz of heavy kernels. This is the one ceiling here to scale by the clock (the exemption from "do not derate" below). A further ×1.27–1.40 slower while the tensor cores run at full rate (fp32 accumulate); ×1.02 with f16 accumulate. |
| L2 effective capacity | 50 MB | **~32–40 MB** | Knee of a two-pass read / prefetch experiments. |
| Per-SM L2→SMEM (TMA) | – | 63–71 B/clk | 36–108 CTAs TMA-reading x from L2 at once (~63 at 108 CTAs); another run of the same test: 53–64. Without multicast, all 132 SMs reach ~70. |
| Per-SM L2→SMEM, every SM filling through multicast | – | N = 256: 33–38 B/clk; N = 128: 21–23 | All 132 SMs pulling (cluster ring fill, x multicast, no compute); growing the ring from 4 to 8 slots gains only 5 %, so this is the throughput ceiling of the multicast fill. Per-slot timestamps inside a real prefill MoE kernel: ~35. |
| Per-SM read rate of cold data vs CTA count | – | 8 / 16 / 32 / 64 / 96 CTAs: 67 / 48 / 44 / 30 / 21 B/clk | Cold DRAM → SMEM. At 64–96 CTAs the whole GPU reads 3.9–4.1 TB/s: HBM bandwidth is being shared out, the per-SM port is not narrow. |
| Per-SM LDG feed | – | ~31 B/clk | Reading x only; same per-SM rate at 36 and 108 CTAs, unchanged from 32 to 112 KB in flight: this is the SM-side port. |
| smem read port | – | LDS 64 B/clk; wgmma operand fetch 128 B/clk | The two queue against each other within an SM. |
| TMA issue latency | – | ~200 cycles (L2) / ~600 (cold DRAM) | Per instruction per issuing thread. |
| Small TMA box | – | ~26 cycles / instruction (1D bulk ~20) | 1 × 128 B row; a paged gather built from these reaches only 0.5–1.5 TB/s. |
| TMA round trip of a 35 KB block | – | ~0.63 µs | |
| Bulk L2 prefetch issued by one SM | – | ~0.25 TB/s | Requests are generated by the issuing SM's TMA. |
| `cp.async.bulk.prefetch.L2` concurrent with a read stream | – | Read stream 4.04 → 2.53 TB/s | Unconfirmed: measured by an external implementation; the original benchmark was not found. |
| DSMEM bulk push | – | Issuing thread stalls 300–430 cycles | |
| Empty kernel | – | ~0.8 µs | |
| Effective execution clock | – | Heavy kernels ≈ NVML reading × 0.88; light segments ≈ 1.0 | Same trace: heavy kernels run at 1,420–1,426 MHz on the nsys GPC clock while NVML reports 1.61–1.63 GHz; light segments 1,602–1,617 MHz. Another method (PLL) gives about 10/11. The peaks in this table (except MUFU) are measured values and already include this discount; do not derate them again. |
| ncu default clock | – | ~1.36 GHz (1.30–1.47 across runs; boost 1.98) | `--clock-control base`. |

## 2. Residency / registers / clusters

| Item | Measured | Notes |
|---|---|---|
| Co-resident clusters (1 CTA / SM) | Cluster size 2 / 3 / 4 / 5 / 6 / 7 / 8 / 9 / 10–16: 66 / 39 / 30 / 22 / 17 / 15 / 15 / 9 / 7 | Output of a `cuOccupancyMaxActiveClusters` query (runtime API: `cudaOccupancyMaxActiveClusters`) for one kernel configuration; re-query per machine and smem configuration. Size 4 cannot fit 32 clusters. Sizes > 8 are non-portable and need the opt-in attribute. |
| One WG owning the SM alone | Reaches only 82–93 % of the rate of two alternating WGs | Stage microbenchmark. |
| FFMA issuing at ≥ 0.6 IPC | The scheduler is greedy; other warps on the same SMSP starve | When both streams issue at > 0.5 IPC, what you see is greedy scheduling, not resource contention. |
| smem above ~163 KB / CTA | L1 carveout shrinks; +16 KB is 0.6 % slower, +28 KB 1.5 %, +64 KB 2 % | One attention kernel whose metadata goes through L1. |
| End times of CTAs with equal work | Full-layer prefill attention: CTAs with the same tile count (648–649) finish ~10 µs apart (overall span 22–29 µs); in lm_head (~105 µs) 3–4 µs apart | In lm_head the slow ones are always the same few SM pairs (TPC level). A static plan cannot remove this; claim work dynamically. |
| C7512 (all wgmma serialized) | One MoE template: ≤ 14 item-width instances never trigger it, ≥ 15 always do; 0.6–9 % slower; tensor pipe 86 % → 74 % (unconfirmed) | Spilling already starts above 12 instances. The threshold holds only for this instance set and compiler (another attention kernel triggered it at 152 registers and was fine at 160). |
| Launch-bounds register limit | With a role branch ptxas cannot prove warp-uniform, ptxas 13.0 refused any region above it, setmaxnreg included (C7602 in 4 placements); with a `__shfl_sync`-broadcast role index, a 384-thread GEMM's consumers compiled at 224 registers, above its 168 limit | 16 warps per CTA → 128 registers; an m64n216 wgmma needs at least 134. |

## 3. Power and clock (700 W cap)

| Item | Measured | Notes |
|---|---|---|
| Prefill / large GEMM at the power limit | Prefill steps 669–696 W at 1,573–1,619 MHz (max 1,980); whole-run average at 16 / 32 concurrent requests (including decode) 685.7 W at 1,658–1,700 MHz | The only throttle-reason bit seen is 0x4 (SW power cap); the thermal bit never appeared. Unmodified SGLang v0.5.23 under the same load reaches only 581–584 W / 1.91 GHz: tighter code hits the limit harder. |
| Where decode starts hitting the limit | One measurement: from 7–8 requests per batch (1 / 2 / 4 / 6 requests: 442–481 / 560 / 635–650 / 664 W); another measurement: 5–8 | The two measurements come from different sources. |
| Is decode at 4 concurrent requests at the limit? | Successive readings: decode steps 615 W; decode steps 632 W, whole-run per-GPU 651–666 W, throttle bit set 65–87 % of the time, 1,811–1,845 MHz; mixed and decode steps 679–691 W | Different code versions and methods; the conclusions conflict. Re-measure every time; do not cite old numbers. |
| Energy, whole-GPU average | HBM 117–152 pJ/B (locked 1,410 MHz: 117, locked 1,620: 127, unlocked: 137, at the limit: 152); BF16 GEMM 1.00–1.06 pJ/FLOP | Whole-GPU power ÷ rate, static power included. |
| Energy, FP8 GEMM at the limit | ≈ 0.6 pJ/FLOP | Estimated: 700 W ÷ the measured real-operand FP8 rate (1,171–1,220 TF/s). |
| exp coefficient in the energy model | ~9 pJ / exp | Estimated power-model coefficient: × 3.8e12 exp/s gives only ~34 W; it is not a whole-GPU average. |
| Energy, marginal at the limit | HBM read ~37, L2 read ~3.9, SMEM write ~6.8 pJ/B; tensor + smem read 0.845 pJ/FLOP | Estimated "effective" coefficients with the tensor cores fully loaded at 700 W, ±15 %, back-solved from one o_proj shape. |
| Energy, marginal bytes of a compute-bound GEMM | 13–25 pJ/B | Estimated, prefill GEMM. |
| Waiting / idle power | ~105–160 W | Two measurements: spinning / idle 105–147 W; in serving, waiting GPUs and idle GPUs are indistinguishable at 157–216 W, fitted 145 / 160 W. |
| Working power | ~720–735 W | Estimated: back-solved from the whole-run average of 686 W minus the waiting segments (at 160 W). The power cap governs a windowed average, so compute segments can momentarily exceed 700 W. |
| Governor reaction time | ~100–150 ms | At the start of prefill the clock stays at max for ~116 ms, then drops to ~1,580 MHz; after that it stays roughly constant for the rest of that prefill. |
| Clock elasticity (d ln t / d ln f) | attention −1.09; cuBLAS GEMM −0.83; W4A16 MoE prefill −0.10 | A 1 % clock drop adds 1.09 % / 0.83 % / 0.10 % time. From cross-GPU comparison. The MoE prefill value (−0.10) was consistent across 4 / 16 / 32 concurrent requests and two machines; attention and GEMM spanned −0.8…−1.1. |
| Power vs frequency | P ∝ f^1.73 | Estimated, GEMM fit. Hiding work that takes fraction x of a step under idle units gives step time ≈ (1−x)^0.42 (estimated). |
| Static power | ~110 W | Estimated. |
| Static variation between GPUs | At the same 690 W, GPUs at 74–78 °C clock 3.5–6 % lower than GPUs at 60 °C; at the limit during decode at 16 / 32 concurrent requests the static difference is 5.5 % | Idle power vs clock at the limit: r = −0.94, −0.91 %/W. |
| Dynamic jitter between GPUs | Per-GPU sd 2–3.5 %, correlation time 10–20 ms, independent across GPUs | At the power limit. |
| Barrier wait | Synthetic probe 4.4–5.5 % (3 machines); 4-GPU locked-clock control 1.2–1.3 % | Probe: the same GEMM bursts on 8 GPUs, a 1-element all-reduce every ~13 ms. |
| Barrier wait, real prefill steps | ~5.9 % (43 / 730 ms); static differences explain only 12–24 % of the wait | Estimated. |
| Data-dependent power: full-rate wgmma | All-zero operands: energy per wgmma −57.3…−58.8 % (locked 1,410 MHz); all-zero 316 W / 1,771 MHz vs normal 680–690 W / 1,600–1,680 MHz; ones 520–560 W vs random ~699 W | Bit-level sparsity changes it only 1–4 %; zeroing a scattered 3 % of rows leaves energy unchanged. |
| Data-dependent power: low duty-cycle mma.sync | Zeroing A / B: clock 1.736 / 1.694 → 1.777 / 1.781 GHz (1 / 16 rows); no MMA at all: 1.96 / 1.94 | Small-M decode MoE kernel; only clock observed, energy not measured. |
| Data-dependent power: one diagnostic variant | Whole prefill MoE kernel energy −40 %, clock 1.55 → 1.88 GHz | The MMA consumed zeros or undecoded raw bits; the conditions are not clean; do not cite as a general rule. |

## 4. NVLink / NVSwitch (single node, 8 GPUs)

| Item | Measured | Notes |
|---|---|---|
| Per-GPU ingress ceiling | 323–330 GB/s | Counting NVLink bytes only (7/8 · B). Multicast write 327, unicast write 330, unicast read 322. This row is authoritative. |
| "8 concurrent multicast sources, ingress 400–450 GB/s" | – | Estimated, not measured: 450 is the spec value assumed in an ideal lower bound; 420 is a fit from a two-stage cost split. |
| Multicast write | 64 KB 1.63 µs, 1 MB 3.20, 2 MB 5.99, 4 MB 11.7, 8 MB 22.8, 16 MiB 45.4 µs (16 MiB × 7/8 ÷ 45.4 µs ≈ 323 GB/s) | Pure write, all 8 GPUs at once; size is the total all-gather size. |
| Single-source multicast egress | 8 GPUs ~85–100 GB/s; 4 GPUs 143 (another record: 175), 2 GPUs 184 | Using several multicast objects does not raise it (tested on 4 GPUs only). |
| Unicast egress | 256 (probe at 32 concurrent requests) – ~340 GB/s | Depends on how the kernel is written. |
| Copy-engine gather | ~150 GB/s; adding stream memory operations costs a fixed ~130 µs | |
| SM pull of large blocks | ≤ 250–310 GB/s, and it occupies SMs | |
| Remote write granularity | 67 MB per GPU: 16 B scattered writes 99–105, full-row writes 361–369 GB/s; 8K rows: scattered 190, full-row 327 | All 8 GPUs writing at once. |
| Rotating the destination GPU by rank | Per call −8 % | The 8 senders no longer all write to the same GPU first. |
| Large all-gather (T × 8192 BF16) | T = 32K: ring 1,395 < multicast 1,449 < NVLS 1,609 µs; 48K: 2,063 / 2,164 / 2,344; T = 512: multicast 40 vs ring 59 µs | 8 GPUs. |
| LL protocol, one hop moving 4 B | 2.32 µs | |
| Multicast flag round trip | 2.64–3.68 µs | |
| Multicast all-reduce | 80–90 % of NVLS peak; 2 MiB 12.49 µs (standard-formula busBW ~294 GB/s) | Best with 16 blocks × 512 threads, ~128 KB in flight per GPU. The original record also says "busBW ~400 GB/s" (unconfirmed: no matching shape was found). |
| Push all-reduce | one-shot: one NVLink one-way trip + ~3 µs fixed; two-shot: two one-way trips + fixed | Each rank receives the other W−1 copies; 8 GPUs are 1.26–1.61× slower than 4 (per-shape baseline table). |
| One-step MoE all-reduce (multimem.red) | Per step at 16 / 32 concurrent requests: BF16 payload +0.5 / +1.1 ms, FP32 payload +1.5 / +2.9 ms | Estimated with a model, not measured. Whether to use it is an engine-design question. |
| FlashInfer GEMM + all-reduce fusion | 0.739× on 8 GPUs (slower than cuBLAS + NCCL) | Public number; slower on all 48 shapes. |

## 5. Synchronization / launch latency

| Item | Measured | Notes |
|---|---|---|
| PDL release | 0.26–0.55 µs, varies with method | Early microbenchmark: release ~0.55 µs after the predecessor's last CTA ends, data visible ~0.37 µs later (one hop ~0.9); another single-GPU constructed chain: 0.26 (exactly one globaltimer tick); attention-chain test 0.25–0.4; after an 8-GPU push 0.5. red.release counter handoff 0.41–0.55 µs. |
| PDL successor landing | +0.26 µs after the predecessor exits on the same SM | globaltimer granularity is 0.256 µs. |
| PDL lead time | Single-GPU constructed test: successor starts 0.05–0.16 µs (at most 0.8) before the predecessor ends; serving nsys medians at 4 / 16 / 32 concurrent requests: 1.12 late, 0.06 early, 0.16 µs late | Early residency is at most ~0.1 µs. |
| PDL chain of empty kernels | 0.6–3.1 µs per boundary | Varies with method and predecessor: a single empty PDL + wait kernel 1.6 in isolation, 2.5 effective inside a chain; other sets 1.87–2.20, 2.4–3.1, 0.61. |
| Carveout blocking PDL | Default 5.02–5.06 µs → 0.42–0.45 µs with predecessor carveout = 100 | Predecessor uses no smem, successor needs smem. |
| Software L2 flag sync inside a persistent kernel | 1.5–2.5 µs per L2 + flag exchange; another set 0.8–4 µs / level | |
| In-kernel rendezvous (fence + atomic) | ~1 µs | Not cheaper than a PDL successor. |
| Cooperative launch attribute | +0.7…1.75 µs / layer | Must wait for the previous kernel to exit completely. |
| Cross-GPU one-hop sync, relaxed / acq_rel | ~0.73 / 2.03–2.06 µs | |
| Cross-GPU primitives (8×H200 ping-pong) | Write-ack round trip 0.93–0.96; sys fence 0.60; release-red / acquire one-way 1.24; flag-sync lower bound ~1.58; data carrying its own flag ~0.64 µs | |
| Cross-GPU barrier | torch symmetric-memory barrier +2.95 µs vs no sync (3.4–4.9 per call in serving); two-phase barrier with PDL on both sides +1.46 µs | |
| `st.release.sys` | Each CTA writes 32 KiB, then `__syncthreads`, then thread 0 releases. At 1 / 8 / 64 / 128 CTAs: unicast writes in flight 1.8 / 1.9 / 5.7 / 8.2 µs, multicast writes in flight 2.0 / 3.2 / 20 / 33.5 µs; empty 1.8 µs | Cost grows with outstanding remote writes across the whole GPU, not just this SM's. A second empty release right after: ~0.93–1.2 µs. |
| Signal folded into the producer epilogue / consumer prologue | 0.1–7.9 / 2.9–8.7 µs slower than the torch barrier | |
| Dependency edges | In-graph event edge CE copy → GEMM 5–7 µs (a 1-thread kernel that waits and then releases: 2.1); dependency that reads peer data 5–6.5 µs (local 1–2); `cuStreamWriteValue32` with fence 17.9 µs | |
| Empty graph node | 0.8–1.0 µs | |
| Ordered grid | 0.94–0.98 µs | |
| Cross-stream event join inside a graph | 0.42 µs (floor 0.26) | Graph capture, successor kernel has the PDL attribute; the join then also becomes a programmatic edge. |
| cuBLAS boundary | ~0.5 µs each | Cannot use PDL. |
| %globaltimer granularity | 32–256 ns, environment-dependent | 256 ns seen under graph replay; average over 30–40 runs, or map per-CTA `clock64`. |
| NVML | Energy counter updates every ~100 ms; clock / throttle bits sampled every ~50 ms | |

## 6. Compile cost

| Item | Measured | Notes |
|---|---|---|
| Compile | NVRTC 1.0–4.3 s / module; FlashInfer CuTe DSL first call 203 s | |
