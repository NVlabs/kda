# W4A16 / low-bit-weight MoE kernels on Hopper

**When to read this file:** to implement or review an MoE or GEMM with 4-bit weights × BF16 activations (NVFP4 / MXFP4 / INT4 weights) on SM90; to choose between W4A16 and W4A8; to replace Marlin or evaluate an off-the-shelf library; or when a W4A16 kernel is stuck and you need to decide which part to change.
Hardware mechanisms (register-file write-back contention, ptxas serialization, PDL) are in `SKILL.md` §4 / §5 / §7; this file covers only W4A16-specific techniques and numbers.

Values are measurements unless marked **estimated** (derived from measurements or bit arithmetic) or **unconfirmed** (the sources contain a single claim and no raw data was found).
Numbers are from H200 SXM (700 W), expert matrices with hidden = intermediate size on the order of 4096, ≤ 32 local experts per GPU, top-8. Re-measure for other shapes. "The reference kernels" are the hand-written kernels this file describes; most timing numbers were measured on the multi-GPU serving variants they were generalized from.

## Contents
1. Which floor the kernel is against · 2. Exact dequantization to BF16 · 3. XOR pre-encoded decode and its lower bound · 4. 6-bit block scale + per-matrix shift · 5. Packed layout · 6. Decode kernel structure · 7. Boundary effects · 8. Prefetch rules · 9. Large-batch kernel and switch point · 10. Fixed-order top-k combine · 11. Ruled-out structures · 12. W4A16 or W4A8 · 13. Off-the-shelf libraries

---

## 1. First find which floor the kernel is against

A W4A16 MoE has three independent floors. Measure which one the kernel is closest to before deciding what to change.

| Floor | How to compute | Typical numbers |
|---|---|---|
| Weight streaming | Weight bytes touched by this call ÷ same-GPU zero-compute TMA read stream | +5.99 µs per extra active expert (27.5 MB), plus ~1.6 µs fixed. The read-stream rate varies with stream size and power state; see `reference/measured.md` §1 |
| Compute-only | Per stage (256 rows × K = 256 × N tokens, two consumer WGs) ≈ max(32N, D + 16N) cycles, where D is the dequant-only time (measured 1,149 cycles) | N = 24 / 32 / 64 / 128: model 1,533 / 1,661 / 2,173 / 4,096, measured 1,819 / 1,928 / 2,501 / 4,131 |
| Per-call fixed cost | Zero-work prologue / epilogue, tail wave, combine, startup chain, replica planning, hot experts | Serving decode kernel: 12.9–31.5 µs above the model lower bound (read bytes ÷ 4.595 TB/s + 3 µs), 14.1–32.9 above the measured zero-compute read stream: zero-work 4–6, tail wave 2.3–7, combine 2.4–4, startup 0–3, planning of per-batch expert replicas 3.2–4; at 26 / 32 rows hot-expert tiles are compute-bound for 5–10 µs |

- Decode (up to a few dozen tokens) sits near the weight-streaming floor; the gap is in the fixed cost. Prefill sits on the compute-only floor and is limited by write-back contention and the board power cap (700 W on SXM).
- The 16N term is register-file write-back contention (`SKILL.md` §4): while the tensor cores write back fp32 accumulators, other instructions that write general registers on the same SMSP drop to about half throughput (×1.15–3.3 depending on the instruction). So dequant and MMA cannot be overlapped as max().
- Report the lower bound as max(bytes ÷ same-GPU read stream, tensor time, dequant time at the minimum instruction count) + about 3 µs per call.

## 2. Exact dequantization to BF16

- NVFP4 = E2M1 codes + one E4M3 block scale per 16 values + one FP32 global scale per tensor. E2M1 has at most 2 significant bits and E4M3 at most 4, so their product has at most 6 and is **exact in BF16 (8 significant bits)**. Weight decode and the weight × activation products are therefore exact with respect to the checkpoint, and accumulation is FP32. The rest of the MoE still rounds: the reference kernels compute SwiGLU in FP32 (with `ex2.approx` / `rcp.approx`), round the intermediate to BF16 once, keep GEMM2 rows as BF16 on full-K tiles (FP32 partial sums on split-K tiles) before an FP32 top-k sum, and write BF16 output.
- Decode with neither a lookup table nor conversion instructions: a mask (`0x81C081C0`, one copy per BF16 half-word) moves the E2M1 sign, 2-bit exponent and 1-bit mantissa directly into the BF16 sign bit, the low 2 exponent bits and the top mantissa bit. The result is E2M1 × 2^-126 (0.5 lands in the BF16 subnormal range) (estimated, by bit arithmetic).
- Make the block-scale register E4M3 × 2^112 (see §4). After one `mul.rn.bf16x2` (HMUL2, scale broadcast to both halves) the product is E2M1 · E4M3 · 2^-14, still a normal BF16 and still exact. The remaining 2^-14 is restored by multiplying the global scale by 2^14 (prefill: ×16384 on the global scale; decode: in two steps, onto the scale or the accumulator).
- Error against an FP64 reference: 2.4–2.9e-3 for the multi-GPU variant of the reference kernels, vs 5.2–5.3e-3 for SGLang's Marlin NVFP4 MoE path, about half. By code review, Marlin rounds each GEMM output (gate, up and down) to BF16 twice: once to BF16, then again after a BF16 multiply by the global scale; the reference kernels round the SwiGLU intermediate once and full-K GEMM2 rows once.

## 3. XOR pre-encoded decode: one ALU instruction fewer, and its lower bound

- Plain decode (mask + shift): 13 instructions per 8 weights = 7 ALU (5 LOP3 + 2 SHF) + 2 IMAD doing shifts + 4 HMUL2.
- **XOR pre-encoding**: at prepare time, XOR each code bit with "the bit it will be combined with at decode time". This is a GF(2) bijection on the code bits, so it is lossless (the host inverts it with Gauss-Jordan; the CPU tests check the pack round trip bitwise). Decode becomes "shift + one LOP3" of the form `(q<<a ^ q>>b) & M`: per 32-bit word 4 LOP3 + 4 shifts (2 IMAD.SHL + 2 SHF) = 8 integer instructions; counting the ALU pipe alone, 7 → 6.
- **Paired-word variant:** two words share one PRMT (`__byte_perm(x, y, 0x6341)`): 6 shifts + 8 LOP3 + 1 PRMT = 15 integer instructions per word pair, i.e. 7.5 per word; with the 4 HMUL2, about 11.5 instructions per 8 weights overall.
- **Proven lower bound (within a restricted model):**
  - Model: the output is a BF16 pair per 32-bit word, produced only by LOP3 with fixed masks, shifts and byte permutes (PRMT); cost is integer instructions per word.
  - Information content forces ≥ 3 shifts + 4 LOP3 = 7 per word. An exact 7/word cover does not exist (exhaustive DFS finds none for n = 1, 2; a mod-16 residue argument extends this to any n). Each PRMT view brings at most 4 new bits, so the floor is 7.5 for word pairs and 8 for a single word.
  - Within this instruction model, stop searching for "a lossless layout with fewer ALU instructions". Changing the output representation or allowing other instructions is outside the proof.
- Balance which pipe the shifts go to: moving all shifts to IMAD.HI is 4–5.8 % slower, all to SHF 1.3–2 % slower; 6 ALU + 2 IMAD is the balance point.
- Do not use the paired variant in latency-bound loops such as a single row: the extra dependency level between the two words costs 1.8–2.1 %. Use it in every throughput-bound kernel.

## 4. 6-bit block scale + per-matrix power-of-2 shift

- The useful E4M3 values are 0 and the bytes 0x40–0x7E (values 2–448); 0x7F is NaN, and the packer rejects non-finite values outright.
- Store f = byte − 0x40 (6 bits). At decode the BF16 scale register is `0x7800 | f << 4`, which is E4M3 × 2^112; two scales share one LOP3: `(w & 0x03F003F0) | 0x78007800`. About 17 instructions per 8 scale pairs (lower bound estimated at 14–15; not worth chasing).
- Scales per block shrink from 4,096 B to 3,072 B (−25 %, about −2.78 % of the whole block: 1,024 / 36,864).
- Scales below 2 cannot be stored. So at prepare time, multiply each matrix's block scales (one matrix each for every expert's gate / up / down) by 2^k (k ≥ 0) so that the maximum lands in (224, 448], and divide the same 2^k out of the global scale. The condition is that every nonzero scale is ≥ 2 after the shift:
  - when the maximum after the shift is exactly 448 (common for ModelOpt-style checkpoints), this is equivalent to "nonzero scales span ≤ 224×";
  - in general only 120× is guaranteed (the smallest E4M3 value above 224 is 240). Example: maximum 240, minimum 1.875 (span 128×) is rejected;
  - when the scales do not fit, **raise an error (ValueError)**; there is no fallback to 8-bit.
- A block whose scale is 0 stores f = 0 (decodes to 2.0) and has its codes zeroed.
- The older description "0x40–0x7F, fall back to 8-bit when it does not fit" is an earlier design whose fallback check has a latent bug. Do not copy it.

## 5. Packed layout (one bulk copy per stage)

- Each expert's [N, K] matrix is cut into blocks of 256 rows × 256 K, ordered [expert][k_chunk][row_block]. Each block is 35,840 B = 32,768 B of codes (16 row groups × 2,048 B, stored in the order the decoder emits MMA A fragments) + 3,072 B of 6-bit scales (16 × 192 B).
- A stage's weights and scales form one contiguous block, so the producer issues a single `cp.async.bulk`; activations are copied separately.
- gate / up rows interleave every 16 rows (8 gate rows + 8 up rows), so one row block yields both gate and up, and SwiGLU runs in registers.
- Read-stream check: 768 blocks × 35,840 B = 27.5 MB / expert; 27.5 MB ÷ 5.99 µs ≈ 4.59 TB/s, matching the same-GPU TMA read stream (estimated).

## 6. Decode: persistent warp-specialized structure

- One CTA per SM, 384 threads: warps 0–7 are consumers (decode in registers + MMA), warp 8 is the producer (claims work, fills the ring with weight blocks and activation tiles), warp 9 issues completion counts, warps 10–11 run the async epilogue. At ≥ 65 tokens warps 9–11 also help gather routed rows.
- No separate sort kernel: each CTA redundantly turns the routing into per-expert bitmaps and a tile table (≤ 32 local experts, one bit per lane).
- Work item = (one token tile of one expert) × (one block of weight rows) × the full K.
  - Work comes from a global queue: lane 0 issues `atom.global.inc.u32` (no warp aggregation).
  - On the hot path the next item is claimed 3–4 stages before the current one ends: −1.1…−1.3 % at 1 row.
  - The stated reason for `atom.inc` over `atom.add` is "ptxas turns `atom.add` into a warp-aggregated atomic and waits for its result immediately"; unconfirmed, there was no separate control experiment.
- MMA choice: `mma.sync` for 8 / 16-token tiles, RS-wgmma for 24–128 tokens. At ≤ 16 tokens use 128-row half blocks with K split across two warps.
- Tail: split the last wave of down along K so every SM has work. Two ways to combine the slices:
  - the earlier design: fence-free `red.relaxed.gpu.add.v4.f32` accumulating into self-zeroing rows. Arrival order is nondeterministic, so the result is not bitwise deterministic;
  - reference kernels: each K slice writes its own FP32 partial-sum slot, and the slots are added in a fixed order at the end (see §10).
- Counters come in odd / even sets; each launch clears the other set, so consecutive launches need no memset.
- Expert order: descending token count, then heavy and light experts interleaved (except the 5 lightest). Weights use `evict_first`, activations `evict_last`.
- Middle segment: +6.0–6.2 µs per extra active expert, i.e. 4.45–4.6 TB/s, equal to the same-GPU TMA read stream.
  - Fraction of the weight-streaming floor reached (real routing, busiest rank): ~80 % at 1 row, 84–85 % at 2–4 rows, 84–87 % at 16–32 rows; 81–90 % at 8–256 rows with synthetic routing.
  - A different method (mean over 8 ranks × 60 layers, denominator = model lower bound) gives 67 % at 1 row. Do not mix the two.
  - The remaining gap is the fixed cost in §1.

## 7. Boundary effects: why changing one side does not pay off proportionally

- The 132 CTAs share DRAM and the read stream moves in lockstep: stages within an item are 0.75 µs apart, across an item boundary 1.5 µs, so each boundary adds ~0.75 µs. Slicing the tail finer adds boundaries that eat exactly the tail-wave savings.
- Issuing the first TMA batch ~1 µs earlier makes the first data arrive ~1.5 µs later: the first 4 stages of every CTA queue on DRAM at once (a whole-GPU flood).
- Weight reading and the consumer pipeline are about equally fast: at 8 rows read-only 57 µs, compute-only 58.5 µs, together 64 µs. The whole-kernel gain from changing one side cannot be scaled from that side's time; measure paired.

## 8. Prefetch rules

- Prefetch only the **second wave** of weights, and only in the **planning segment**: 2 segments at 16 rows gives −2.1 µs; 1 / 3 / 4 / 5 segments, or later segments, are no better.
- Prefetching the first wave is slower (132 CTAs rush DRAM together); in the 1- and 2-row kernels prefetching is 0.5–1.2 µs slower.
- Prefetching later stages from inside the kernel is 7–12 % slower: demand loads merge onto the in-flight prefetch fills and return later.
- External measurement: with `cp.async.bulk.prefetch.L2` running concurrently, the read stream drops from 4.04 to 2.53 TB/s (unconfirmed, external implementation).
- L2 retains only ~40 MB; bound the prefetch gain by the byte fraction (case 6).

## 9. Large-batch kernel and the switch point

- Structure:
  - 2-CTA clusters, token tiles loaded via TMA multicast.
  - Work items are 128-row weight blocks (2I/128 for GEMM1, H/128 for GEMM2); token width 32–256 in steps of 32 (an expert's last block can be up to 240).
  - Within one launch: count routes, order experts (heavy first), gather into per-expert tiles; GEMM1 (TMA-stores BF16 after SwiGLU) and GEMM2 claim from the same queue. GEMM2 trails GEMM1 of the same expert by a fixed lag (16 plan slots in a single launch, 6 with multiple chunks (unconfirmed)).
  - down rows are pushed to `recv[slot, token]`; a separate finalize kernel does the optional RMSNorm and the top-k sum.
  - Beyond one chunk, consecutive launches resume from a cursor and are chained with PDL.
- 2-CTA multicast loses on the decode kernel (−7 % at 128 rows); use it only for large batches.
- **Instance-count limit:** this kernel is fine with ≤ 14 item-width template instances; at ≥ 15, C7512 always fires and wgmma in the whole function is serialized; spilling already starts above 12. Measured 0.6–9 % slower; tensor pipe 86 % → 74 % (unconfirmed). The threshold holds only for this instance set and compiler. NVRTC does not print this warning by default; see `SKILL.md` §5.
- **Switch point:** switch to the large-batch kernel once there are about 64 routes per local expert and routes × H × I ≥ 2^33 multiply-adds, with the threshold capped at 2049 tokens. Over 16 shapes, automatic switching is on average 0.6 % slower than the per-point best; a fixed switch at 2049 is 12.4 % slower.
  - The switch is a fitted rule, not an autotuner: you cannot time kernels on the spot during graph capture, and the two kernels are not bitwise equal to each other, so choosing by timing would make the output depend on timing.
  - With automatic selection, if the large-batch kernel's buffers are missing during capture, the call falls back to the small-batch kernel. With an explicit threshold that picks the large-batch kernel, missing buffers are an error inside capture; reserve its buffers before capture.
  - Under expert parallelism, compute the threshold from the local-expert fraction (local experts / global experts, in (0, 1]).

## 10. Fixed-order top-k combine

- The top-k sum is FP32 in a fixed order: routes sorted by tile index or slot, split-K partial sums added in K-slice order. Repeated calls are bitwise identical.
- The older version, which accumulated in tile-ready (arrival) order, differed by 1 BF16 ulp between runs at M ≤ 32 (unconfirmed). The fixed order kept whole-engine bitwise fingerprints usable (`engine-checklist` reference/lossless-validation.md §5); an arrival-ordered sum within tolerance is not a defect.

## 11. Ruled-out structures (write-back contention is the common cause)

Write-back contention is charged per SMSP to instructions that write general registers, not per pipe and not per warp. Moving a role to another warp / WG therefore does not escape it; the only lever is how many general-register writes each weight needs.

| Structure | Result |
|---|---|
| Cross-warp ping-pong (two WGs alternate MMA / dequant) | Two WGs together reach only 1.4–1.5× of serial (fully parallel would be 2×); same contention |
| 4 consumer WGs | 1,767 / 1,901 / 2,434 cycles, on par with 2 WGs |
| Separate dequant WG writing smem + SS-wgmma | At N ≤ 32, SS is limited by smem bandwidth (1,024 + 16N), and the dequant still pays the contention; at least 2,048 extra cycles of smem traffic per stage |
| Dual streams / one wide + one narrow stream | +1–7 % |
| Table-lookup decode | Ruled out on paper: no fewer instructions, and the LDS cost ≈ the compute of a whole stage |
| Prefill ping-pong | One WG reaches only 91 % of peak; the main loop is limited by smem fill (~35 B/clk/SM) |

## 12. W4A16 or W4A8

- Decode is bound by the weight stream: W4A8 and W4A16 read the same weight bytes, so the weight-streaming lower bound is the same; no paired timing confirms the speed is the same (estimated).
- Prefill: an FP8 wgmma (k32) takes the same time per instruction as a BF16 k16 one, halving tensor time. But NVFP4 → E4M3 cannot be lossless (E2M1 × E4M3 products have up to 6 significant bits, E4M3 only 4), and the activations also drop to FP8. So W4A8 is a precision choice, not a free speedup (estimated).
- e4m3 `mma.sync` on sm_90 expands in SASS into conversions + FP16 HMMA (one attention kernel became 1.85× slower overall after switching to it); W4A8 goes through wgmma.
- MXFP4 (E8M0 scale per 32 values): the scale is a pure power of 2 and can become a BF16 exponent directly. As long as the product stays in BF16's representable range (E8M0 exponents go up to +127, and `6 × 2^127` already exceeds BF16), products are exact too; codes decode as in §2 (estimated).
- INT4 + BF16 / FP16 group scale: products can exceed BF16's significant bits, so exactness is not guaranteed; measure the error against an FP32 reference (estimated).

## 13. Off-the-shelf libraries

| Implementation | Slower than the reference kernels (read-stream-bound) by | Conditions |
|---|---|---|
| Marlin NVFP4 MoE | 2.0–3.5× (decode shapes); 1.8–3.4× (8–16K tokens / call, busiest GPU) | Same GPU, real routing; about 2× the error, see §2 |
| FlashInfer / TRT-LLM SM90 CUTLASS mixed-input | 1.8–2.1× | Same GPU; random MXFP4 weights, autotuned; its epilogue skips the per-route norm (slightly less work) |
| Humming (NVFP4; a third-party low-bit kernel library, available in SGLang as the `humming` MoE runner backend) | 1.7–2.2× | Same GPU |
| A third-party INT4 (g32) MoE kernel library | 1.5–2.1× | A different 4×H200 machine; random INT4, 2.9 % more bytes per expert; its tuning rules mapped onto the same shapes |

- Ratio = library time ÷ reference kernel time. These libraries' GEMMs use only 25–37 % of HBM bandwidth (the reference kernels 76–82 %), so their middle segment is slow by itself; the reference kernels' remaining gap is in the fixed cost (§1).
- Library speed is not the hardware limit. When replacing Marlin, do not use Marlin's output as a bitwise reference (it rounds each GEMM output twice); compare against an FP32 / FP64 reference.
