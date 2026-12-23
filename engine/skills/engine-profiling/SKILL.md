---
name: engine-profiling
description: >-
  How to capture and read profiles of a live multi-GPU LLM inference engine. Use when setting up nsys, CUPTI,
  NVML or in-process Python sampling; splitting wall clock into scheduler steps, or time to first token along each
  request's path; classifying GPU gaps, slowest-rank waits and the critical path; turning a kernel gain into an
  engine-level gain; A/B testing in a CUDA-graph engine; startup and memory breakdown; or a slow first request (JIT,
  lazy loads, GC after ready).
  Not for: production monitoring, pre-ship checks (engine-checklist), design and workload choices
  (engine-design), kernels (KDA’s `kernel-profiling` and hardware skills).
---

# Engine profiling: capturing and reading profiles of a live multi-GPU inference engine

The methods apply to any engine with a scheduler loop, multi-GPU collectives and CUDA graphs; the examples come from one multi-GPU SGLang deployment (`cases.md` has the details).

Terms. A **level** is one concurrency setting of the benchmark. **Ready**: when the engine reports it can take requests, after startup and its own warm-up. **Recorder**: an always-on per-step / per-request log inside the engine (1.3); `tools/patches/sglang_prof_hooks.diff` is an example for one engine version only (SGLang v0.5.23). **Cold minus warm**: the same client and seed run twice in one launch, first with every JIT cache empty at engine launch, then warm; the difference per window, request or step is the one-time cost. **PDL**: programmatic dependent launch (a kernel starts early and waits in-kernel for its predecessor).

| File | Read when |
|---|---|
| `cases.md` | an item cites (case N) and you need its numbers and conditions |
| `reference/nsys.md` | before enabling an nsys option; missing tables or frames, stop hangs, clock alignment, overhead |
| `tools/README.md` | a tool's inputs, outputs and limits; porting; cold-start audit steps; designs of tools not included |
| `tools/` | the example patch (SGLang v0.5.23 only), steady-state reducers, cold-start probes |
| `tools/capture/` | calls per shape at patch points as served (CUDA graphs included) and real inputs, for kernel tasks; an SGLang step recorder |

Start here: first profile → recorder and step NVTX in the engine (1.3, 3.1; port the example patch), nsys per 1.1, step table from `nsys_step_reduce.py`, coverage (3.2) and overhead (2.1) before §4. Before trusting a table → §2. Worth it? → §5, §6. Slow first request or first pass → §8. Invariants and JIT fixes → `engine-checklist` §1. Several agents profiling → §9. Time to first token → §10.

## 1. Capture recipe
**1.1 nsys on a multi-process engine: many options are accepted but record nothing or hang the engine.** Start from the tested recipe (case 1; all options in `reference/nsys.md`) and export a short check window first at every launch.

**1.2 Sample Python stacks in-process**: a daemon thread in the scheduler process reads `sys._current_frames()` every few ms (case 1). Samples land at GIL hand-offs, so attribute idle time as (a function's share of samples in GPU-idle windows) × (total idle), not gap by gap (case 5).

**1.3 Read magnitudes from an always-on lightweight recorder; use traces only to locate.** Log per step host time, batch composition, GPU span, the waiting queue and why admission stopped; per request, under the client's request id, entry, tokenizer, queue arrival, admission, first-token emission and detokenizer times; NVML separately. The recorder can stall too (cases 2, 3, 19).

## 2. Profiler artifacts
**2.1 Measure profiler overhead in the same launch**: per level, the same prompts uncaptured, then captured. It is largest at low concurrency, where the engine is host-bound (×1.13 at 1 request with full capture and CPU sampling); compare profiled shares only within a build; check a measurement patch's own cost with a no-op variant (case 2).

**2.2 nsys creates or inflates stalls.** A stall the uncaptured pass or the recorder does not show is an artifact: report totals with and without it (case 2).

**2.3 Exclusive-time rules are accounting, not savings.** "First to start owns the overlap" (`excl_ns`) lets an early side-stream copy absorb main-stream kernels; "main stream first" (`excl_main_ns`) charges off-path side-stream kernels in full. Read the critical path (4.6), then measure paired (case 4).

## 3. Splitting wall clock into steps
**3.1 Put step NVTX ranges on every rank's scheduler thread; map kernels to steps by correlationId.** A step is one call of the scheduler's batch-run function; label it with mode, batch size, rows per step kind and a CLOCK_MONOTONIC anchor, and read the step id after the step, since the engine may assign it inside (case 3).

**3.2 Report in-step coverage of GPU activity first.** Work issued between steps is missing from per-step tables, which then look clean (one baseline: 25–55 % inside steps; case 3).

**3.3 Split wall clock by step kind, then by interval union into "a compute kernel is running" vs not.** "GPU idle 1–2 %" hid 6–12 % of wall clock with no compute kernel running (case 4).

## 4. Reading the timeline
**4.1 Classify each GPU gap by why the next activity did not start earlier** (`gap_loc.py`): inside one graph; host (the launch call began after the gap began); launch (the call was still running when the gap began); dependency (the call had returned by then: stream or event wait). Count host time only where it overlaps GPU idle (case 5).

**4.2 Separate waiting for the slowest rank from true idle.** Match the n-th collective of a step across ranks and split each duration into the wait for the last rank and transfer (formula: case 5); then ask which rank arrived last and why (for example clock jitter).

**4.3 Slow GPU or uneven split?** Divide each layer's main MoE kernel time per (step, layer, rank) by the all-rank mean and correlate adjacent layers: near 0 → per-layer routing imbalance; high and tied to certain GPUs → GPU speed (case 6; → `engine-design` §2).

**4.4 Removing one sync often moves the wait to the next sync point.** Judge by step wall clock; what works is skipping the whole exchange at an outer level (case 7; → `engine-design` §4, `engine-checklist` §5).

**4.5 A shorter kernel is not a shorter step, and the whole step is too noisy to show it**: take the changed kernel's own per-step time as evidence and check that other segments did not move (case 8). A PDL kernel's duration includes its wait, so not all of it is saveable (case 4).

**4.6 Critical path** (`crit_path.py`): walk back from the last-ending activity via its same-stream predecessor (a PDL wait goes to the predecessor) or whatever ended last before it started. Dependencies are guessed, so measure savings paired; side-stream work surfaces once the path shrinks (case 9). For a path made of many few-µs kernels, see `engine-design` §7.

**4.7 Sweep each hot kernel's stock latency over its shape range for cliffs**: out to the admission limits, densely where traffic is dense, in unit steps near the mode, both sides of every analytic threshold (tile sizes, waves, split heuristics, bucket and chunk edges, kernel switch points), timed as served. Look for steps, not slopes, and weight a cliff by the traffic past it: step height × calls per step × the share of steps past the edge (`kernel-task-contract` case 13).

## 5. Converting component gains to engine-level gains
**5.1 Weight a verify-step change by the pure-verify share of wall clock**, per batch size (formula: case 10). The per-request decode share (latency − TTFT) overestimates, and acceptance-length gains convert only ×0.2–0.4. Separate readings of stacked changes do not add up: measure them together (case 11).

## 6. In-engine A/B in a CUDA-graph engine
**6.1 A runtime switch that only changes a Python global makes the A/B an A/A for calls replayed from captured graphs**: the kernel sits in graphs captured at startup, and replay runs no Python. Capture every affected graph once per variant and check that every switch succeeded on every rank; unsure → a fresh launch per variant (case 12).

**6.2 Two graph sets in one launch can favor the first captured** (~0.5 % in an A/A): run one seed per capture order (case 12).

**6.3 Interleave A B B A only between variants that do similar work per token**, after an uncounted warm-up run per level. When one does much less work per token (e.g. low-bit vs full precision), back-to-back runs heat the GPUs and lower their clock at the power cap, understating the lighter variant: cool down before each run and repeat (case 12).

**6.4 Build and load every variant's JIT modules at startup**: one lazy compile inside a measured run turned noise into −10.5 % (case 12).

**6.5 Normalize speculative-decoding A/Bs by acceptance length**: greedy acceptance drifts even on a bitwise-identical draft path, probably because batching varies with timing, and throughput follows (case 12).

**6.6 Replay A/B inside the engine**: after the real graph replay, replay the same inputs N times alternating variants, with the same decision on every rank; skip a graph that samples or updates its inputs in place, or restore its state and RNG before each replay and the real call's output, state and RNG before serving resumes. Time varied ±0.3–0.5 %; a replay of the real call's variant that differs from its output beyond the path's own run-to-run variation flags a race; gains from lower power cannot show (case 13).

**6.7 Inject host-side delay to measure sensitivity**: add a few ms to one CPU-side exchange and compare per-level slowdown; no slowdown → removing it gains nothing. It does not model a slower host overall (case 14).

**6.8 Inject delay into one kernel to measure what its time is worth end to end**: several delay sizes on every rank at once, at a locked clock; sensitivity = step-time change ÷ injected time per step (~1 on the critical path, ~0 hidden, above 1 when it pushes other work late). Measure it only for kernels that overlap other work (waited on, or on a side stream), per step kind and level, and take 1 elsewhere (TTFT: 10.6); the slope holds for small savings only (design: `tools/README.md`; case 14).

## 7. Workload and memory profiling
**7.1 Make both sides of an A/B see the same prompts**: replay history turns from data and discard generated tokens, pick each run's conversations from a per-run seed, and stratify by length so each run matches the nominal length mix (case 15).

**7.2 Free reserved memory can still fail to fit a new segment**: read nvidia-smi per process (it includes NCCL), `memory_reserved` over time and allocator snapshots (`snap_analyze.py`), not live tensors (case 16).

**7.3 Break startup into phases** (`boot_phases.py`). Graph-capture time depends on warm container JIT caches; clearing only the Triton cache does not reproduce a fresh container (case 16).

## 8. One-time stalls after the engine is ready
**8.1 Steady-state methods price one-time costs at 0; measure cold minus warm on a true-cold engine**: every JIT cache empty, a fresh container, several cold launches, and before timing only the real client's start-up sequence (case 17). Compare per window, request and step, on varied traffic: held-out shapes, logprob, non-greedy sampling, tiny requests, a soak (case 20).

**8.2 Record every compile, lazy load and slow first call after ready**: a CUPTI injection probe, Python compile hooks and a poll for compiler processes (`tools/README.md`). Some lazy loads write nothing to disk and hide behind GPU work, so read their cost from cold minus warm; predict variants no launch triggered with `speccls.py` (case 18).

**8.3 Fix every forbidden event after ready and justify each allowed exception, one by one** (`jit_analyze.py`); never "ignore anything under X ms" (case 18). Other one-time stalls (GC in every process, allocation after a cache flush, first-request paths) show in cold minus warm and the recorder; "ruled out" needs data too (case 19).

**8.4 An empty event list may mean a dead probe**: accept only with evidence that every applicable probe stayed live after ready on every rank and a validator passes on every run, checking the probes the target stack actually uses (`jit_validate.py` is an example for one stack); after changing the validator, rerun its negative controls (`jit_negctl.sh`, the example validator's companion) (case 20).

## 9. Claims when several agents profile
**9.1 Every "at the limit" or "closed" claim carries its measured artifact and basis** (file, floor compared with, clock and power state, cold or warm, which pass). Only "closed by data" closes a question, never "closed by pricing" (estimated too small to matter); an agent with GPU access confirms or refutes a claim before others build on it (case 17; Hopper example: `sm90-hardware` case 17).

## 10. Time to first token
**10.1 Split each request's TTFT along its path, not by GPU time**: entry (HTTP, template, tokenizer), queue, its own prefill steps, delivery of the first token. Label every queued moment by what ran (other requests' prefill, decode, nothing) and why admission waited (KV or running-request capacity, prefill budget, order). Prefill can be a few % of GPU time and most of TTFT: 6 % and 70 % at 1 concurrent request (case 21).

**10.2 Join client records to recorder rows by request id**, else by prompt length and time window, and report the match rate (99–100 %, case 21). Take TTFT from unprofiled runs: one profiled run showed two thirds of TTFT with no step running (case 21).

**10.3 Kernel share = direct + indirect.** Direct: the request's own steps, whole (a faster kernel shortens the step, other requests' rows included). Indirect: other requests' steps on its path before its last chunk ends; a step after that is delivery (10.4). Split each step by op with a profiled composition per step kind and size. Waits for KV or running-request capacity are a throughput effect: report them apart. Entry, steps' host overhead and streaming are engine work.

**10.4 The first token can wait for the next step**: an overlap scheduler that processes a step's results after launching the next step holds them until that launch returns, a whole step when the launch blocks the host, as a synchronous prefill does. It was 24 % of TTFT at 32 concurrent requests (case 21). Time delivery as its own segment; the fix is in the engine.

**10.5 Read shares over the requests in a band around each percentile** (p85–p95 for p90), per stratum (first turn or follow-up × context bucket), as Σ kernel time ÷ Σ TTFT. Rank on p50 and p90; a p99 from a few hundred requests rests on a handful.

**10.6 TTFT sensitivity defaults to 1** (the same steps, each shorter). Where indirect time is a large part of TTFT, measure it by delay injection (6.8) at small amounts: queueing is convex, so the slope overstates a large speedup's gain (a replay with scaled op times extrapolates further, `tools/README.md`).
