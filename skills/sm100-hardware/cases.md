# Cases: contract evidence and incidents (GB300)

When to read: a contract or pitfall in `SKILL.md` needs its full evidence. "Soak" means running the application with
all candidate kernels together for 10–20 minutes.

## 1. Barrier lifecycle
- **Incident.** A cluster-split kernel initialized its receive mbarrier (init + init fence) in one warp while warp 0
  armed it with expect-tx a few lines later; the first CTA barrier came after both. When warp 0 ran ahead it armed an
  uninitialized barrier, the peers' pushes completed against a bad phase, and a CTA could wait forever or exit while
  peer copies still targeted its shared memory. In the application: "unspecified launch failure" or a hang within
  20–150 s.
- **Fix.** One `__syncthreads()` before the arm: 5 of 5 soaks died before, 0 of 3 after, 11 of 11 twenty-minute soaks
  of the fixed set alive.
- **Why tests missed it.** The benchmark replays one call at a time with uniform start times; a range sweep ran 30 timed
  replays and 2 checked calls per shape; 13 M standalone calls passed.
- **Related.** A barrier initialized for one arrival but arrived on by every warp gave error 719; armed bytes missing
  the TMA out-of-bounds zero fill hung; a wrong parity gave a launch failure; aliased parities on reused ring slots
  deadlocked.

## 2. Launch dependency (PDL)
- A kernel launched as the PDL dependent of the kernel that publishes its schedule never executed the wait and polled
  release/acquire flags instead. It was not shown to fail on its own (turning PDL off did not stop the crash of case 1);
  adding the wait cost 2.1 % of that kernel's score.
- Used correctly, PDL took 2 / 3 dependent empty kernels from 2.75 / 3.94 to 2.37 / 3.46 µs.

## 3. Grid-wide progress
- A reduction in which every CTA spins until all `gridDim.x` CTAs arrive, in a plain launch: with one of 152 SMs held it
  could not finish until that SM freed; in a co-run test no call ran until the kernel holding half the SMs ended.
- A cluster grid sized by `cudaOccupancyMaxActiveClusters` progressed with 148 SMs free but stalled once 12 or more were
  held.
- Controls: a 152-CTA grid barrier stalls with 8 or 76 SMs free; with 32 SMs free, 16 and 32 CTAs progress and 33 stall.
- Cost: 1.41 µs plain, 1.38 µs with the cooperative attribute (152 CTAs); the attribute works under graph capture, and a
  grid that cannot be co-resident is rejected (error 720) instead of hanging. It guarantees residency only within its
  own grid; cluster peers are always co-scheduled.
- With a co-runner holding half the SMs and streaming HBM: slowdown 1.34× for a row kernel, 1.5–1.9× for a cluster-split
  kernel, 1.9–2.7× for a kernel whose merging CTAs poll other CTAs' partials; kernels that need full residency did not
  start until the co-runner ended (~45 ms).

## 4. Cluster shared memory
- A CTA exiting while peer copies still targeted its shared memory caused "unspecified launch failure" (case 1).
- Exiting right after DSMEM writes to a leader, before the cluster barrier, crashed with error 719. An ablation probe
  must not exit early before a cluster rendezvous either.
- Push completion: a push that completes on the receiver's mbarrier is not in any bulk group, so the sender's
  `cp.async.bulk.wait_group.read 0` does not cover it. Overwriting the source right after issue corrupted 0 of 1.92 M
  receives (the control, overwriting before the push, gave NaN on the first call), so the test could not show the
  race.
- A CTA pushing into its own shared memory through the shared::cta → shared::cluster bulk copy passed 44,000 calls
  under two toolchains, although PTX's text asks for another CTA as the target.

## 5. Tensor memory
- No incident recorded; alloc and dealloc costs are in `reference/measured.md` §5.

## 6. Async-proxy fences
- Consumer side: without every consumer fencing (`fence.proxy.async.shared::cta`) between its reads of a ring slot and
  the slot's release, a delayed consumer read could see the next unit's data: 12 of 99 runs differed on one node, 0 of
  15 on another; the fence cost ~0.1 % (875.6 vs 874.5 µs summed).
- Issuer side: lanes 1–31 issued bulk reads of other CTAs' partials relying on lane 0's proxy fence: 0 failures in
  27,000 calls, while a control that skipped the arrival wait failed on call 3.
- A cross-CTA handoff that worked: the writer stores, passes a barrier, then `fence.proxy.async.global` + release; the
  reader acquires, then `fence.proxy.async.global`, then issues its TMA.

## 7. Tensor-core completion
- No incident recorded; completion latency is in `reference/measured.md` §7.

## 8. State across calls
- One path left a unit counter non-zero; the next call, on another path, skipped work and the kernel was rejected.
- Workspaces and counters shared between calls were safe only because calls never overlapped (one stream, set up at the
  first eager call).
- A timing harness freed inputs that tensor maps still referenced and read freed memory.
- Generation form that worked: a grid barrier on a never-reset 64-bit arrival counter, where launch e waits for
  (e + 1) × G arrivals.

## 9. Cross-CTA flags
- ptxas hoisted a plain `ld.global.cg` poll out of its wait loop, found in the SASS; the kernel spun forever until the
  poll became `ld.relaxed.gpu`.
- A readiness word written and polled with plain / `.cg` accesses never failed in 23 perturbation configurations and
  soaks; the hoisted poll above shows how such code can still fail.
- Relaxed poll, then one acquire: an acquire on every iteration invalidates L1 each time.
- Costs: dependent GPU-scope atomics relaxed 841 vs acq_rel 1,580 cycles; a flag published with a plain store and
  polled with `.cg` under a full HBM stream arrived after a median 1.54 µs, p90 2.56.

## 10. Pitfall evidence
- **Loads moved by ptxas**: sunk below the first `__syncthreads()` or past a reduction; `asm volatile` did not pin them;
  a runtime-zero dependency or a min-CTAs-per-SM launch bound did.
- **64-bit division** by a runtime value: two ahead of the first load +0.35–0.59 µs; replacing the division CALLs by
  32-bit math fixed another kernel's prologue; a TMA issue loop with one 64-bit divide per copy issued 5.3 copies per µs
  per SM, 12.7 without.
- **Code generation**: a conditional store became a real branch, +5–7 %; a runtime-selected register array became
  STL/LDL; warp-collective ops in divergent code hung or serialized.
- **Waves**: 152 → 153 CTAs +4.5 %, 608 → 609 +18 %; clusters past the co-resident count +4.43 µs; 100 KB shared
  memory per CTA cut an LDG stream from 5.8 to 4.4 TB/s while ≤ 96 KB did not.
- **Launch checks**: over-limit shared memory fails with "invalid argument", and an unchecked failed launch timed as a
  fast kernel.
- **Hints**: software L2 prefetch slowed every stream tried; evict_first helped large TMA streams after a dirty flush
  and 256-bit LDG (4.58 → 5.70 TB/s), while on the other loads nc / evict_first / .cs / .lu made no difference
  (5.70–5.72 TB/s).
- **Static splits**: some SMs were slower than others in every run; a dynamic queue gained 5 %.
- **Toolchain**: plain `-arch=sm_100a`, `sm_103a` or `sm_100f` failed to build tcgen05 code under nvcc 13.0 and 13.2
  (the embedded generic PTX rejects it); `cudaDeviceProp::clockRate` is gone in CUDA 13.2.

## 11. Testing synchronization
- Passive repetition: 13 M standalone calls, and a serialized `CUDA_LAUNCH_BLOCKING=1` run, never reproduced the case-1
  race.
- Perturbation: a debug build delaying one warp role, one CTA class or a pseudo-random quarter of (CTA, warp) pairs by
  8k–20k cycles (4–10 µs) at entry, 23 configurations × 100 replays, each output compared with an unperturbed reference
  under a 20 s timeout. Positive control first: the original kernel hung on its first call; the fixed one passed every
  configuration.
- Delays at each reviewed synchronization point, each checked first on a version known to fail.
- Soaks: the full candidate set died in 5 of 5 runs within 150 s, while single-kernel and pairwise soaks of 10–15 min
  did not fail.

## 12. Not hardware-specific
- Numerics: summing fp32 P while multiplying bf16-rounded P broke that task's older RMS limit (1.20 against 1.10 ×
  stock); `-inf - -inf` produced NaN until guarded.
- Discrete outputs: a kernel's selected set differed from stock's at a threshold boundary in 15 of 19,456 steps in the
  application, while the benchmark rows and range sweep were bitwise equal.
