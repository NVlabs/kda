# Small kernels and their boundaries: fusion, PDL, repack, prefetch

**When to read this file**: a step runs many kernels of a few µs each, as decode often does, or a chain of kernels takes far longer than its inputs and outputs require. It lists the options, when each tends to help, and a cheap way to rule it out. The order and the numbers are starting points from other systems; your engine may differ. The best boundary depends on the neighboring kernels, so this is easier to explore inside the engine than on one kernel alone.

Terms: a **chain** is a run of adjacent kernels on one stream; **PDL** (programmatic dependent launch) lets a kernel start before its predecessor has ended. **Repack** means storing weights, or other tensors, in the order a kernel reads them. Examples come from one 8×H200 deployment and, marked GB300, one single-GPU deployment. "Case N" is in `cases.md`; hardware figures without a case are from `sm90-hardware` (§6–§7, cases 6, 10, 21 and `reference/w4a16-moe.md`) and `sm100-hardware` (§1, cases 2, 10).

## 1. Finding the opportunity
- A small kernel's time is usually its launch, a few dependent memory accesses and the handoff to the next kernel. For scale: on GB300 a graph node costs ~0.85 µs back to back and a dependent DRAM load ~0.5 µs, so a 2 µs kernel has little body left to optimize. Removing, merging or overlapping it usually pays more.
- A table of one step's kernels in stream order is a good start: time, grid, inputs, outputs, and what the next kernel waits for. Candidates are the chains far above their floor; runs of adjacent kernels under ~10 µs are one common form (case 40), one slow step among fast ones is another (case 43).
- A chain's floor is roughly what limits its external work at the served shape (bytes ÷ the bandwidth of the memory they come from, math, or dependent loads), plus the launches that stay exposed. Launches can overlap with work, so it is best compared with the chain's measured span, overlaps counted once. The distance to the floor says more than the number of kernels or their share of time.
- When bytes or math set a kernel's time, its body is the better place to work.

## 2. Options, in an order that often works

| Option | Tends to help when | Cheap check | Seen so far |
|---|---|---|---|
| Remove | a copy, cast, permute or clone only adapts layouts; most of a grid is empty; layers recompute the same result | replay the chain with that kernel's captured output in place | often pays (cases 16, 35, 40) |
| Fuse (§3) | each consumer row or head needs only its own part of the producer's output | replace the intermediates by captured values of the same shape, so later kernels do the same work | the largest gains (cases 30, 40, 43) |
| PDL (§4) | a handoff gap stays on the critical path, and both kernels support it | compare the gap with the PDL floor | small per handoff, bodies unchanged |
| Repack (§5) | the stored layout forces gathers, permutes or small copies | a read-only stream over old and new layout | from 1 % to large (cases 16, 44) |
| Prefetch (§6) | memory is idle just before the kernel, and the bytes fit in L2 | run with the data already in L2 | small inside a kernel, negative across kernels (cases 26, 41) |

Earlier options remove handoffs that later ones would only shorten. Trying them one at a time keeps each effect visible.

## 3. Fusion
- Good candidates: norms, rotary embedding, gates, KV store, casts, softmax with argmax, sampling chains, metadata glue, all-reduce with the norm after it. On GB300 three such chains ran 2–3× faster in the engine (case 43).
- Much of the gain comes from fewer launches and fewer round trips to memory, so it depends on how many kernels disappear. Some comes from replacing a poor step inside the chain, such as a softmax that ran one block per row (case 43). One all-reduce + norm fusion saved 2–7 µs per layer on a model with several kernels behind the all-reduce, and nothing on one whose two kernels were already near their bound (case 30).
- Merging a small kernel into a large persistent one tended to lose, 4–10 µs per layer: an in-kernel flag exchange cost 1.5–2.5 µs against ~0.25 µs for a PDL release, and SMs stay occupied until the last block ends (case 40; `sm90-hardware` cases 10, 19).
- Fewer kernels is not always better: a routing kernel split in two went 4.08 → 2.29 µs (case 40). The chain's measured time decides.
- Fusion can move rounding points. Keeping the original ones makes the result easier to accept; the best structure may also change with the row count.

## 4. PDL
- It hides the successor's launch and setup behind the predecessor's tail. On GB300 a chain of 2 / 3 dependent empty kernels went 2.75 / 3.94 → 2.37 / 3.46 µs.
- Some gaps cannot shrink: in one tuned decode step most of ~210 handoffs were already at the PDL floor, 0.1–0.9 µs each. Common blockers are a predecessor that fills the register file, stream joins, and library kernels that do not support PDL.
- Typical shape: the successor is launched with `cudaLaunchAttributeProgrammaticStreamSerialization`, does its independent work first (parameters, plans, its own weights), calls `cudaGridDependencySynchronize()`, and then reads the predecessor's output. The predecessor calls `cudaTriggerProgrammaticLaunchCompletion()`, which only allows the successor to start: it makes no data visible and frees no resources. The overlap is opportunistic: it begins once every predecessor block has triggered or exited, so a predecessor that waits for its successor can deadlock. It needs Hopper (compute capability 9.0) or newer and one stream; elsewhere the kernels simply run in order.
- What has gone wrong:
  - Data read before the wait can be stale. A polled flag does not replace the wait, and the compiler may move loads marked read-only (`ld.global.nc`, `__ldg`, `const __restrict__`) above it; the SASS shows where the wait landed.
  - Reading an older kernel's output before the wait has worked where every kernel in between waits before it triggers, but that rests on completion order; only the kernel that waits has a documented guarantee.
  - A predecessor without shared memory can block a successor that uses it. Changing the shared-memory carveout helps that pair but can slow later kernels.
  - Triggering at entry can squeeze the next kernel onto few SMs, and a kernel that needs its whole grid resident can hang beside one that started early.
- A PDL kernel's duration includes its wait, so chain spans compare better than kernel durations.

## 5. Repack: weight layout
- A helpful unit is what one pipeline stage consumes: stored contiguously, in the order the kernel reads it, with its quantization scales alongside, so a stage needs one bulk copy. Operands used together, such as gate and up weights, can share a block.
- A packed 4-bit MoE layout on H200, one ~35 KB block per stage, streamed at the GPU's plain read rate. Where a GEMM already read at 94 % of that rate, a contiguous layout added 1–1.5 % (case 44).
- Activations count too: splitting them along rows instead of columns removed a permute copy, −501 µs per layer (case 16).
- Worth planning for: conversion at load, with a bitwise check of the unpacked weights; one layout that suits every kernel and row count that reads the tensor; the extra memory; and a visible error, rather than a silent fallback, for tensors that do not fit the format.
- No measurement on Blackwell yet.

## 6. Prefetch
- L2 capacity bounds it. With all weights in L2 one decode MoE kernel was 12–15 % faster, but L2 could hold only 6–26 % of a layer's reads (cases 26, 41).
- Inside a kernel, fetching the second wave of weights during planning saved ~2 µs at 16 rows; fetching the first wave, or prefetching at 1–2 rows, was slower.
- Across kernels, a side-stream prefetch saved 0.6–2.2 µs per call on one GPU and cost 0.2–2.6 % throughput in the engine (case 26). Limiting its bandwidth barely helped and a larger shared-memory carveout made it worse; the extra kernel and graph edge are the likely cause, not a proven one.
- Next to a running stream it competes for bandwidth: on GB300 every stream tried got slower. An idle-memory window has not been measured there.
- Often the simplest form is a PDL successor that loads its own weights before its wait.

## 7. Confirming it in the engine
- Single-GPU gains may shrink or change sign in the engine (case 42), so a paired A/B there is the more reliable evidence. When the step is too noisy, the chain's own time per step, with the other segments unchanged, is a reasonable substitute.
- Fusion and PDL add synchronization, where mistakes may show only under real load. A second reader of the code has found bugs that millions of standalone calls missed.
- A chain within ~10 % of its floor, or an option whose cheap check fails, is a natural place to stop. Writing down what did not work saves the next person the same attempt.
