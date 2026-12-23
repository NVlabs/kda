---
name: kernel-profiling
description: >-
  Designing, timing, profiling and bounding NVIDIA GPU kernels: the design order for compute-bound kernels (the pipeline
  and its per-iteration cycle budget first, then the longest dependency chain, cut cycle by cycle), timing the way the
  kernel runs, a fixed clock and cycle counts, overlap tests, critical paths by stall injection, microbenchmarks, Nsight
  Compute (collecting, reading reports, warp-specialized kernels, tails, analysis scripts), nsys, SASS, and the
  theoretical limit. Use when designing or writing a compute-bound kernel (a steady-state main loop such as attention or
  GEMM, warp-specialized or not), timing or comparing kernels, profiling or reading an ncu report, writing a
  microbenchmark, finding what limits a kernel, or judging whether it is at the hardware limit.
---

# Kernel profiling: design the loop, measure, find the critical path, know when to stop

For any NVIDIA GPU. Measured examples are in `cases.md` (case N), code templates in `reference/recipes.md`
(recipe N), Nsight Compute details in `reference/ncu.md`, report-analysis scripts in `scripts/`. A GPU's measured
limits are in its hardware skill, where you have one; Blackwell-only items (tensor memory, tcgen05) are marked.

## Compute-bound kernels: design the loop first

Compute-bound: the math term sets the theoretical limit (§7) and the work is a steady-state loop, often
warp-specialized, so speed is cycles per iteration. A small memory-, latency- or launch-bound kernel (e.g. a decode-side
kernel of a few µs) is not: it is won mainly by fusion and PDL, then by sweeping launch shapes (§5), timed in its real
launch context (graph replay with its neighbors, §1); ncu, replaying it alone at its own clock with flushed caches (§6),
is of limited use there. For a compute-bound kernel, in this order:

1. **First design the whole pipeline, before code**: stages, warp roles, buffers, what overlaps with what, and a cycle
   budget per iteration for each role and unit (§3), which bounds the iteration interval.
2. **Only then cut the longest chain, cycle by cycle**: microbenchmark the exact instruction variants and their overlap
   (§3), find the critical role or stage by stall injection (§4), and shorten it by moving work to another unit, another
   warp or another stage (software pipelining across iterations), or by removing handoffs. Each move is an option to
   measure, and can lose: it competes for issue slots per sub-partition, register-file ports and shared or Blackwell
   tensor-memory bandwidth (overlap test, §3), and can change the numerics (check the task's precision bound).
3. **Re-measure in time as well as cycles** (heavier tensor work can pull the clock down, case 1), and climb the ladder
   (§7) toward the limit.

## 1. Time it the way it runs

- **Measure what the target runs, the way it runs it**: usually CUDA-graph replay, timed by CUPTI (first kernel start
  to last kernel end) or by events around many back-to-back replays, median over trials. Check that the span covers
  all the work: a kernel on another stream escapes events recorded on yours.
- **Keep launch overhead out**: eager launches re-run in a loop leave GPU bubbles, so the loop times the host; events
  around one small launch include the launch (case 2). Replay a graph or queue launches back to back.
- **Fix the clock for comparisons when you can** (§2); take the final number under the target's own conditions.
- **Interleave comparable variants** (ABAB) in one process, rotating the order, over several fresh allocations; report
  median and spread, and re-run a win in a new process; an identical copy of A timed alongside shows your noise
  (case 2). With a free clock this suits kernels of similar power draw only: a 16-bit kernel and its quantized
  version, timed in turn, disturb each other (the power-hungry one pulls the clock down for the other). Lock the
  clock for such comparisons, or record each run's clock (§2).
- **L2 state**: time the state the target leaves, warm or cold: it can decide which variant wins (case 2). A zero-fill
  "cold" flush leaves L2 dirty and the kernel pays the write-backs; a read flush leaves it clean; idling does not
  drain it.
- **Check every launch** and every `cudaFuncSetAttribute`: a failed launch times as a fast kernel (case 2).

## 2. Fix the clock, count cycles

- Count SM-internal work in cycles (`clock64()`): the count does not change with the clock, the time does. Convert to
  time at the clock the kernel really ran at.
- **Fix the clock** for comparisons and cycle work where the free clock moves under your loads (power cap, heavy
  tensor work, kernels of different power; check it as below), the first way that works (recipe 1):
  1. **Lock it**: `nvidia-smi -i <gpu> -lgc <MHz>,<MHz>`, directly or through `sudo -n` (admins sometimes allow only
     that command; `sudo -n -l` shows what you may run), or your job runner's lock option. Reset with `-rgc` when done.
  2. **No permission: let Nsight Compute hold it**: `ncu --clock-control base --cache-control none --launch-count 1
     --metrics gpc__cycles_elapsed.max <prog>` profiles the first kernel in one pass, and the GPU stays at base while
     that process lives, for every process on it, children included. Check that ncu reports `1 pass`: with its
     default sections it takes several passes and the clock is not held (case 1). A process ncu instruments cannot
     also time with CUPTI: to run a CUPTI-timed benchmark at the held clock, start it from a profiled parent that
     stays alive, with `--target-processes application-only` (recipe 1). Each launch in the profiled process costs
     far more host time than a small kernel runs (case 1): time inside the kernel or behind a blocker kernel.
  3. **Neither**: record cycles and the clock of every run.
- **Check the clock during every measurement**: in the timed kernel, MHz = 1000 × Δ`clock64` ÷ Δ`%globaltimer` ns, or
  sample `nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_event_reasons.active -lms 250` in the same job (its clock
  reading can run high under a power cap; trust the in-kernel value). A boost lock does not hold against the power
  cap, and under the heaviest loads even a lower lock can drop (cases 1, 6): for fixed-clock work, discard runs whose
  clock fell.
- **Memory-bound cycles change with the clock**, since memory latency is fixed in time: measure memory-bound kernels,
  their limits and their slopes at the clock they really run at (case 5).

## 3. Cycle budget of the critical loop

- For the steady-state loop, estimate cycles per iteration for each unit and warp role: each pipe (tensor core, FMA,
  ALU, special function) as executed warp-level SASS instructions ÷ the measured warp-instruction rate (a rate quoted
  in lane operations per clock, such as FFMA, ÷ 32); memory as bytes per SM ÷ the measured per-SM rate;
  synchronization as handoffs and completion waits. The iteration interval is at least the busiest unit's term and the
  longest loop-carried dependency cycle, including rings between roles (a ring's round trip, work plus handoffs, ÷ its
  buffers in flight). The largest bound is the candidate bottleneck.
- **Measure the cost of the exact instruction variant you use** (recipe 3): operand location (registers, shared or
  Blackwell tensor memory), shape, dtype and issue form can each change it (case 3).
- **Overlap test, alone vs together** (recipe 4): run work X and work Y alone, then together on one SM, sized so each
  alone takes about as long. Together ≈ max(alone): they overlap; ≈ sum: they serialize; in between: contention. Look
  at both slowdowns: one side can stay unchanged while the other doubles (case 4). To name the contended resource,
  vary the instruction kind, which sub-partition the warps sit on, and the issue rate.
- **Reconcile**: the budget along the critical chain should match the measured cycles; a gap means a missing term.

## 4. Critical path by stall injection

- Delay one point (a warp role, phase or pipeline stage) by a spin of N cycles, sweep N (e.g. 0, 100, 200, 400, 800),
  and plot kernel cycles against the delay added along the critical chain (the measured delay per visit × the point's
  visits on the chain; recipe 5). Slope ≈ 1: the point is on the critical path; ≈ 0: it has slack; the N where the
  slope rises bounds that slack. Try each role and phase.
- **Fix the clock** (§2). Memory latency is fixed in time, so a memory-bound kernel's slack in cycles depends on the
  clock: lock it at the clock it really runs at, such as boost, which holds when power is low (case 5). Where that
  clock cannot be locked (the free clock can sit above the highest lockable one), measure free and record the clock.
- **Read each segment**: a point can absorb small delays and turn critical beyond its slack (case 5). Slopes above 1
  mean the delay propagates, through a ring or a phase relationship between roles.
- **One binary for every N**: read N from device memory, so one SASS and one captured graph serve the sweep; a
  compiled-in spin can change the code around it (case 5).
- Inject in every CTA (and on every rank of a multi-GPU kernel) to price a cost all of them pay; inject in one to see
  whether it alone sets completion (case 6). A point right after a polling loop can inflate the slope; compare it with
  a point before the poll (case 6).
- **Bound a change before building it**: removing the piece (ignoring the wrong output), or keeping only its
  synchronization and data movement (a skeleton), shows the most that speeding it up can buy.

## 5. Microbenchmarks

- **Sweep the parallelism** (CTAs per SM, threads, bytes in flight, stages) and keep the best: the same loop can differ
  several-fold (case 7). The peaks behind the theoretical limit (§7) come from such sweeps.
- **Use realistic data**: all-zero or constant operands draw less power and can be compressed by the memory system
  (case 7); generate random values, not random bits, which include NaN and Inf.
- **Keep the compiler from deleting or folding the work**: consume results (e.g. a store under a predicate that is
  false at runtime), use runtime operands, and read the SASS of the timed loop (case 7).
- **Build variants from one source, each its own kernel instance**: an unrelated change can move ptxas scheduling.
  Confirm a microbenchmark's effect on the real kernel; the two can disagree even in sign (case 7).
- **In-kernel timing**: stamps (recipe 2) or compile-time early exits. Stamps cost time and can move or split a warp:
  compare with an unstamped build (case 7).

## 6. Profilers and SASS

- **ncu gives counts, not time**: it replays each profiled kernel alone, flushing the caches (`--cache-control all`)
  and holding its own clock (`--clock-control boost` by default in 2026.x, `base` in older releases), so durations
  differ from your timer (case 8). `--clock-control none` keeps your clock (under a lock of your own, ncu's default
  replaces it); `--cache-control none` keeps your L2 state for a one-pass collection.
- **Collect**: build with `-lineinfo`, then `ncu --set full --import-source yes -k regex:NAME -c 1 -o NAME.ncu-rep
  <prog>` (`-k` matches the function name). `--set full` replays each profiled kernel tens of times and slows the
  whole program: filter, and allow the time. Put ncu inside a launcher (`uv run ncu ... python x.py`), not around it.
  Smaller collections, launch selection and replay failures: `reference/ncu.md` §1.
- **Read with `scripts/`**, which need no GPU: derived values and rule results, stalls per source line and per warp
  role, and PM-sampling timelines (plotted; the CLI's pages only export them as raw instances). Usage:
  `reference/ncu.md` §7; how to read a report: §2–4.
- **Traps when reading**:
  - In warp-specialized kernels `long_scoreboard` is often warps parked at mbarrier waits, not memory (check the
    sampled instruction): split the samples by warp role, find the role the others wait for, and read the tensor pipe
    inside the active time (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`) (`reference/ncu.md` §3).
  - Idle SMs hide behind good-looking pipes: compare `_active` with `_elapsed` and `sm__cycles_active.max` with
    `.avg`. Tails, partial last waves and uneven work show at the end of the SM-activity timeline (case 12).
  - A stall sample is charged to the instruction waiting to issue (the consumer of a slow result) and can land on
    instructions that never or rarely execute: compare samples with executions. Rule estimates are suspects.
- **After a change, re-profile**: the counter it targeted should move. Faster without that, find out why (clock,
  power, cache) before building on it (`reference/ncu.md` §5).
- **nsys** for the timeline: with PDL, kernels overlap, so attribute exclusive time, not duration; capture in-process
  with `--capture-range=cudaProfilerApi` (attaching from outside can deadlock); `--cuda-graph-trace=node` can hang
  (case 8).
- **SASS** (`cuobjdump -sass`): look for spills, hoisted or sunk loads, CALLs from integer division, a loop wrapped
  around each asynchronous issue, branches instead of predicated stores, and where waits land. Compare the hot loop's
  SASS between variants before trusting a timing difference. The same SASS hash means the same instructions; with the
  same resource usage (`cuobjdump -res-usage`: registers, shared memory), constants, inputs and launch too, there is
  nothing to time (`reference/ncu.md` §5).

## 7. The theoretical limit and the ladder

- **Theoretical limit**: the time this computation needs on this GPU under ideal conditions, derived from measured
  hardware peaks, not from your implementation: the compulsory bytes (at the granularity the hardware transfers) at
  the best measured bandwidth, the compulsory math at the best measured rate of the unit it needs, and the dependency
  latency the algorithm cannot hide; take the largest, assuming perfect overlap. Peaks come from microbenchmarks swept
  for their best case (a hardware skill, where you have one, lists them); datasheet and library numbers are hypotheses
  (case 9).
- A problem too small to fill the GPU is bounded by the work one SM must do at per-SM rates, plus latency, not by
  whole-GPU peaks (case 9).
- **Ladder**: theoretical, reachable (theoretical plus costs this hardware cannot avoid, each shown by a measured
  variant and a hardware reason) and current; attribute current − reachable by cause (case 10).
- A bound computed from your own implementation (its bytes, instruction count or structure) is not a limit.

## 8. When to stop

- A kernel is at the limit when it reaches 0.95 of the theoretical limit's speed; or when the remaining gap is
  attributed piece by piece, each piece shown unavoidable on this hardware by a measured variant and a hardware
  reason, and at least two alternative structures failed to remove it.
- Otherwise you stopped by decision; record at what fraction of the theoretical limit.
- Changes below the noise you can resolve are not worth chasing; check what the score rewards: gains on rarely used
  sizes may not carry to common ones (case 11).
