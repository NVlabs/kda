# Nsight Compute: collecting and reading reports

When to read: `SKILL.md` §6 points here. Written against Nsight Compute 2026.3; `ncu --help`, `ncu --list-sets` and
`ncu --list-sections` are the authority for your version. Running a program under ncu needs the GPU; `ncu --import`,
the scripts and everything that only reads a report do not.

Contents
1. Collecting: commands, options that change what you measure, picking the launch, failures
2. Reading a report: the top-level split and seven dimensions, stall reasons, where samples land
3. Warp-specialized kernels
4. Patterns: signal → cause → first fix
5. After a change
6. Numbers that disagree, and ncu's rules
7. Python API and scripts

## 1. Collecting

| Purpose | Command |
|---|---|
| Which kernels run, how long each takes | `ncu --metrics gpu__time_duration.sum -o survey.ncu-rep <prog>`, then `ncu --import survey.ncu-rep --print-summary per-kernel` (a framework program launches many kernels: the report can be tens of MB) |
| Full report (first look) | `ncu --set full --import-source yes -k regex:NAME -c 1 -o full.ncu-rep <prog>` |
| Hot lines only (about a dozen passes) | `ncu --section SourceCounters --section WarpStateStats -k regex:NAME -c 1 -o src.ncu-rep <prog>` |
| A few metrics (one or two passes, table on stdout) | `ncu --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,... -k regex:NAME -c 1 <prog>` |
| Timelines only | `ncu --section PmSampling -k regex:NAME -c 1 -o pm.ncu-rep <prog>` |
| Details page as text | `ncu --import full.ncu-rep --page details` |
| Per-line source and SASS | `ncu --import full.ncu-rep --page source --print-source cuda,sass` |
| CSV | `ncu --import full.ncu-rep --page raw --csv` |

- Give `-o` an extension: without one, 2026.3 writes `.ncu-repz` (both load the same). ncu writes no report when it
  profiled nothing (`No kernels were profiled`: `-k` matched nothing, `-s`/`-c` skipped past the launches, or the
  program exited first) and refuses to overwrite one without `-f`.
- `--set full` replays each profiled kernel about 40–50 times (one pass per metric group); only that kernel is
  replayed, the rest of the program runs once but slower. `--metrics` reaches metrics no section collects.
- **Sets** (2026.3): `basic` (default: LaunchStats, Occupancy, SpeedOfLight, WorkloadDistribution); `detailed` (adds
  compute and memory workload analysis, SourceCounters); `full` (adds InstructionStats, PmSampling, SchedulerStats,
  WarpStateStats, roofline charts, `gr10x_UTCMMA_*`, NVLink tables); `pmsampling`; `roofline`; `nvlink`. 2026.3
  removed 2026.1's `PmSampling_WarpStates`: stall reasons over time come from PmSampling's timed warp samples.

### Options that change what you measure

| Option | Default | Effect |
|---|---|---|
| `--clock-control base\|boost\|force-boost\|none` | `boost` (2026.1–2026.3; `base` before) | ncu holds the SM clock while it profiles, and after a one-pass collection for the rest of that process (`SKILL.md` §2). `none` keeps the clock the GPU runs or your own lock. Read the clock a report ran at from `sm__cycles_elapsed.avg.per_second` |
| `--cache-control all\|none` | `all` | every replay pass starts with flushed caches (a cold L2). `none` keeps them, but later passes see what earlier passes left: collect what you need in one pass, after a warm-up launch |
| `--replay-mode kernel\|application\|range` | `kernel` | `kernel` saves and restores the memory a kernel writes and reruns only the kernel; `application` reruns the whole (deterministic) program per pass; `range` replays a range of launches as one workload |
| `--graph-profiling node\|graph` | `node` | `graph` profiles a whole CUDA graph as one workload, kernels overlapping as in the real run |
| `--pipeline-boost-state stable\|dynamic` | `stable` | the tensor-core boost state; `stable` keeps runs comparable |
| `--warp-sampling-interval 0..31` | auto | optional: stall-sampling period 2^(5+value) cycles; lower gives more samples on a short kernel |
| `--pm-sampling-interval`, `--pm-sampling-buffer-size` | auto | timeline period and device buffer |

- Under a lock set outside ncu (`nvidia-smi -lgc`, a job runner's option), the default `--clock-control` replaces it
  while ncu profiles, and after a one-pass collection for the rest of the process (`boost` then means the highest
  clock the card can be locked at, which can sit below its free clock): pass `--clock-control none`.
- A locked clock does not cap power: during the long replay of `--set full` a power-hungry kernel can drop below it.
  Compare percent-of-peak numbers only at the same clock.
- A percent-of-peak that rises when the clock falls marks a latency-bound kernel: a wait of fixed nanoseconds spans
  fewer cycles at a lower clock.

### Picking the launch

- `-k regex:NAME` matches the function name; `--kernel-name-base demangled` matches the full name with template
  arguments, spelled as ncu prints them (`name<(int)1>`, not `name<1>`): copy them from a survey. `-s N` skips N
  matching launches, `-c N` profiles N. List names with the survey, or
  `cuobjdump -res-usage <binary> | grep Function | cu++filt`.
- Profile one call from Python with a small driver and `--profile-from-start off`:
  ```python
  import torch; from mykernel import run                  # the entry point under test
  args = make_inputs()                                    # a real workload's shapes and values
  run(*args); torch.cuda.synchronize()                    # warm-up: JIT, autotuning, caches
  torch.cuda.profiler.start(); run(*args); torch.cuda.synchronize(); torch.cuda.profiler.stop()
  ```
  (`cudaProfilerStart/Stop` in C++). NVTX ranges: `--nvtx --nvtx-include "range/"`.
- Check what you profiled: warm-up launches, autotuning and other template instances shift which launch `-s`/`-c`
  pick. Read the demangled name in the report first.
- Timelines of later kernels in one multi-kernel collection can come back empty: collect one kernel per report for
  timelines, or raise `--pm-sampling-buffer-size`. A kernel under ~20 µs has few PM samples.

### Line info and source

- `-lineinfo` in the nvcc command (`extra_cuda_cflags=["-lineinfo"]` for a PyTorch extension, `CMAKE_CUDA_FLAGS` for
  CMake builds; Triton has it already). Never profile a `-G` build.
- When a framework drops line info or its startup dominates, profile a standalone harness: the same kernel
  specialization, helpers, launch, representative inputs and cache state, built with `-lineinfo`; check that its SASS
  matches the original build (§5).
- `-lineinfo` should leave the SASS unchanged: check that the profiled build and the build you time hash the same (§5).
- `--import-source yes` embeds the source at collection, read where ncu runs; when the build's paths do not exist
  there, add `--source-folders DIR,...`. Source cannot be added to an existing report.
- A kernel without line info (a JIT-compiled DSL kernel that does not take `-lineinfo`) still has per-instruction
  samples: `extract_stall_hotspots.py` then ranks SASS instructions by offset, `--page source --print-source sass`
  shows them, and `--roles` takes SASS `offsets`.
- Count line records in a binary: extract cubins with `cuobjdump -xelf all <binary>`, then
  `nvdisasm -g <cubin> | grep -c '//## File'`; zero means no line info.

### When collection fails

| Symptom | Cause and fix |
|---|---|
| `ncu ... uv run python x.py` never profiles and never returns | ncu injects into the launcher: `uv run ncu ... python x.py`, or give ncu the interpreter |
| `ERR_NVGPUCTRPERM` | no counter access; it comes from whoever starts the machine or container (driver option `NVreg_RestrictProfilingToAdminUsers=0`, or `SYS_ADMIN`) |
| The kernel fails only under ncu, from the second pass on | replay restores global memory only. Blackwell tensor memory not released (`tcgen05.dealloc`, `relinquish_alloc_permit`) before the CTA exits makes later passes fail: fix the teardown. Uninitialized inputs take different paths per pass: initialize them. Work that must not repeat (counters across launches, host-mapped memory): `--replay-mode application` |
| Very slow | fewer sections; a smaller representative input; `--replay-mode application` when the kernel writes gigabytes (each pass saves and restores them) |
| PM sampling empty | not collected; a vGPU or MIG instance; a very short kernel; a later kernel of a multi-kernel collection |
| `Could not deploy stock section files` | HOME not writable; ncu falls back to its installed sections, results unaffected |

## 2. Reading a report

**Step 0, is it what you think it is**: the demangled kernel name and launch shape; the clock
(`sm__cycles_elapsed.avg.per_second`); the duration (`gpu__time_duration.sum`).

**Step 1, the top-level split**:

| `sm__throughput` | `gpu__compute_memory_throughput` | Reading |
|---|---|---|
| high | low | compute-bound: which pipe (dimension 4) |
| low | high | memory-bound: which level, and is the traffic necessary (dimension 6) |
| both high | | the units are busy: compare the useful bytes and operations with the theoretical limit before ruling out implementation changes |
| both low | | latency- or occupancy-bound, or SMs idle (dimensions 1–3): the common case for a slow kernel |

Then look up the dimensions the question points to. A warp-specialized kernel needs §3 first.

**1. Launch geometry and occupancy**: `launch__grid_size`, `launch__waves_per_multiprocessor`,
`launch__occupancy_limit_{blocks,registers,shared_mem,warps}` (CTAs per SM each resource allows; the smallest names
the limit), `sm__maximum_warps_per_active_cycle_pct` (theoretical) and
`sm__warps_active.avg.pct_of_peak_sustained_active`
(achieved).
- Fewer CTAs than SMs: whole SMs idle for the entire kernel (normal for a persistent kernel).
- Waves between 1 and a few, not an integer: the last wave runs partly empty. For CTAs of equal length the idle share
  of CTA slots is `1 - waves / ceil(waves)`.
- Achieved far below theoretical: CTAs finish unevenly, the grid is small, or the kernel is short.
- Low occupancy is not a problem by itself: kernels that keep state in registers or tensor memory run few warps by
  design. Judge it by its effect, warps with nothing to issue.

**2. Balance across SMs (the tail)**: `sm__cycles_active.{avg,min,max}`, `sm__cycles_elapsed.{avg,max}`, the PM series
`TPC.TriageCompute.sm__cycles_active.avg.per_cycle_elapsed`.
- `max / avg` well above 1 or `min / avg` well below: uneven work per SM.
  `sm__cycles_active.avg / sm__cycles_elapsed.avg`
  well below 1: SMs idle for part of the kernel.
- Max − min of about one CTA's run time: wave quantization, not uneven inputs; the fix is the schedule.
- Uneven work comes from input-dependent loop counts, early exits, static assignment. A modest `max/avg` of the work
  does not rule out a tail: when the longest CTAs start last, SMs still idle at the end.
- The WorkloadDistribution section (default set) prints the avg / max / min / sum rows per unit and a rule when one SM
  runs much longer; the timeline shows the shape (dimension 5).
- On a kernel of a few microseconds, launch and drain are a large share of the elapsed cycles: an active share near
  two thirds and a clock reading (`sm__cycles_elapsed.avg.per_second`) a few percent low are normal there (case 12).
  Judge its tail from the timeline and min / max over the average.

**3. Stall reasons and hot lines**: aggregates `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio`;
per instruction `smsp__pcsamp_warps_issue_stalled_<reason>` over `smsp__pcsamp_sample_count`.

| Reason | The warp waits for | Usual cause | First move |
|---|---|---|---|
| `long_scoreboard` | an L1TEX result (global, local memory); in warp-specialized kernels also an mbarrier try-wait | load latency; handshakes (§3) | more loads in flight, async copies, locality |
| `short_scoreboard` | an MIO result: shared memory, MUFU, dynamic branch | shared latency, bank conflicts, transcendental chains | fewer or wider shared accesses, independent work between |
| `wait` | a fixed-latency dependency | a dependent chain with few warps | interleave independent chains |
| `math_pipe_throttle` | the pipe of its next instruction | that pipe is oversubscribed | find the pipe (dimension 4) |
| `mio_throttle` / `lg_throttle` | room in the MIO / local-global queue | too many shared, MUFU / global, local instructions | fewer, wider accesses; remove local memory |
| `barrier` | sibling warps at a barrier | uneven work before the barrier | balance, fewer barriers, mbarriers between roles |
| `membar` | a fence | fences, proxy fences | narrower scope, fewer, off the critical warp |
| `sleeping` | sleep or backoff | `__nanosleep`, sleep-hinted mbarrier waits | expected for waiting roles |
| `no_instructions` | an instruction fetch | instruction-cache misses, very short kernels | smaller hot loop (dimension 7) |
| `not_selected` / `selected` | nothing: eligible / issued | | `selected` is the useful work |

In kernels that are not warp-specialized, a large `long_scoreboard` share is memory latency (check dimension 6 before
blaming bandwidth), a large `barrier` share uneven work between barriers, and a small `selected` share warps that
mostly wait.

Where samples land:
- On the instruction waiting to issue, the consumer of a slow result: look back to the load or MUFU that feeds it.
- A wait at a barrier lands on the instruction after `BAR.SYNC`; an mbarrier wait on the branch that loops on the
  try-wait's result.
- On instructions that never executed (often after a taken branch), even as `selected`: check `inst_executed` per
  instruction first.
- Piled on rarely executed instructions (a loop exit, the instruction after a backward branch): divide samples by
  executions; thousands of cycles per execution on an instruction whose inputs are ready is the branch's shadow.
  Time it directly with clock reads before working on it.
- Inlined library code (CUTLASS, CuTe) is attributed to the innermost header line: `extract_stall_hotspots.py
  --binary` ranks the kernel's own lines from the full inline chains.
- Waiting by design is not a problem: a load warp between tiles or a store warp before its epilogue idles harmlessly.

**4. Pipes and issue**: `smsp__issue_active.avg.pct_of_peak_sustained_active`, `sm__inst_executed.avg.per_cycle_active`,
`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_{active,elapsed}`, `sm__pipe_{fma,alu}_cycles_active`,
`sm__inst_executed_pipe_{xu,lsu,fp64,uniform}`, `sm__pipe_tma_cycles_active`, `sm__mem_tensor_cycles_active` (Blackwell
tensor memory; tcgen05 metrics such as `utcmma` are absent before Blackwell).
- One pipe near peak with `math_pipe_throttle`: that pipe limits. Move work off it (part of a transcendental to an
  FMA polynomial when `xu` saturates and `fma` idles; address math to the uniform datapath) or remove instructions.
- Issue near peak with `selected` dominant: every removed instruction helps (wider loads, packed math, hoisting).
- Tensor kernels: the tensor pipe's share of active cycles near peak means the running SMs keep the pipe busy with
  the MMAs they issue. Before putting the rest on idle SM time (dimension 2), check the useful operations per cycle:
  padded or redundant MMAs keep the pipe busy too, and a different instruction shape can do more per cycle, as a
  larger K can. Well below peak, the pipe waits on data, a role or a handshake.
- Tensor pipe at 0% on GEMM-, attention- or convolution-shaped work: the math runs on FMA. FP64 activity in FP32
  code: a `double` literal or function.

**5. Timelines** (PM sampling): `sm__cycles_active` per cycle elapsed, IPC, tensor pipe and DRAM throughput over the
run. Read them with `plot_timeline.py`, or export the raw series with
`ncu --import r.ncu-rep --page raw --csv --print-metric-instances details --metrics <series>`.

| Shape | Reading |
|---|---|
| flat high, clean drop | balanced |
| flat high, then a slope or a long low stretch | tail: partial wave or uneven work (dimension 2) |
| flat low | small grid, or warps mostly stalled |
| compute and DRAM alternating | loads and math do not overlap: pipeline the loads |
| slow ramp, flat middle | a prologue, usually fine |

Series of different replay passes have their own time bases: compare shapes, not positions.

**6. Memory**: `gpu__dram_throughput`, `dram__bytes_{read,write}.sum`, `lts__t_sector_hit_rate.pct`,
`l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (sectors per
request), `smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio`,
`l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`.
- DRAM near peak: bandwidth-bound, move fewer bytes. DRAM low but the kernel slow: latency or something else.
- Sectors per request near the ideal is coalesced; well above it means scattered lanes. The ideal is the number of
  32-byte sectors the active lanes' addresses touch: the bytes ÷ 32 for an aligned full warp (1, 2, 4, 8, 16, 32 for
  1- to 32-byte loads), one more when it is misaligned. Few useful
  bytes per stored sector (of 32): few lanes write per store.
- L2 hit rate low with a working set that should fit and data that is reused (not a cold first pass): the access
  order evicts it (tile order, cache hints).
- Bank conflicts: trust the per-instruction wavefronts (`memory_l1_wavefronts_shared` against `..._ideal`) over the
  rule's estimate.
- TMA and other asynchronous copies do not appear in the LSU instruction and request metrics: read their traffic from
  the L2 and DRAM counters and `sm__pipe_tma_cycles_active`.

**7. Code generation**: `smsp__sass_inst_executed_op_local_{ld,st}.sum`, `launch__registers_per_thread`,
`smsp__thread_inst_executed_per_inst_executed.ratio`, `sm__icc_requests.sum` per `smsp__inst_executed.sum`.
- Local memory with "0 bytes spill": an array indexed by a value ptxas cannot resolve lives on the stack
  (`cuobjdump -res-usage` shows `STACK:`). Any local access in a hot loop costs.
- Threads per instruction well below 32: divergence or predication. `BRA.DIV`, `WARPSYNC` or `YIELD` in a loop that
  should run converged means the compiler could not prove convergence.
- Instruction-cache misses growing with `no_instructions`: the hot loop is too large; unroll less, move cold paths out.
- A rarely taken path in the same kernel still changes how ptxas allocates and schedules the hot loop: keep fallbacks
  in their own kernel.

Name the values behind a conclusion: "DRAM 6% of peak and 71% of samples `long_scoreboard` on two loads" is a finding;
"memory-bound" is not.

## 3. Warp-specialized kernels

Warps with different roles (a TMA producer, an MMA issuer, compute warpgroups, an epilogue or store warp) hand work to
each other through mbarriers and named barriers, while the copy and tensor engines run asynchronously. Aggregate
stall reasons mix warps that wait by design with warps that work: read the kernel role by role.

| Wait | SASS | Where samples land |
|---|---|---|
| mbarrier try-wait | `SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [addr], phase`, then `@!P0 BRA` to a retry loop (often out of line, with `YIELD`, or `NANOSLEEP.SYNCS` for a sleep hint) | `long_scoreboard` on the branch after the try-wait; `sleeping` / `wait` on `NANOSLEEP` |
| named barrier, `__syncthreads()` | `BAR.SYNC` | `barrier`, on the instruction after it |
| fence | `MEMBAR`, `FENCE` | `membar` |

So `long_scoreboard` here is mostly handshakes, not memory, and a waiting MMA warp does not mean idle tensor cores
(case 12).

- **Split the samples by role**: `extract_stall_hotspots.py --roles roles.json --binary <profiled binary>`, with
  ```json
  {"roles": {"producer": {"lines": [[44, 54]], "warps": 1, "file": "my_kernel\\.cu$"},
             "mma":      {"lines": [[56, 80]], "warps": 1},
             "epilogue": {"offsets": [["0x2a00", "0x2f80"]], "warps": 4}}}
  ```
  `lines` are inclusive ranges, matched to the kernel function's own lines with `--binary`; `offsets` are `[start,
  end)` SASS offsets (add a wait's out-of-line retry block to the role that branches to it); `warps` is the role's
  warps per CTA; `file` an optional regex. The first matching role takes an instruction; few samples should land in
  no role.
- **Shares follow the warp layout, not the work**: samples split evenly over the SM's four sub-partitions, then over
  the warps sharing each. Work out each role's expected share from the layout before reading shares as time; compare
  working against waiting within a role.
- **The pacing role** is the one the others wait for: its samples are mostly working, and the other roles' wait sites
  are handshakes it signals. A role that waits by design has nothing to gain.
- **The tensor pipe decides whether instructions matter**: near peak inside the active time, the running SMs keep it
  busy; once the useful operations per cycle and the active share of elapsed cycles are checked, the rest is idle SM
  time (tail, waves, fill and drain at tile boundaries) or wasted MMAs: change the schedule or the MMA shape, not a
  role's other instructions. Well below, the MMA issue waits on a role: that role's loop is the lever.
- **Find the critical handoff** with stall injection (`SKILL.md` §4), one edge at a time.
- **Split the time per step** before budgeting a loop: whole-kernel time ÷ steps also counts setup, the epilogue,
  tile transitions and the tail. Measure the steady-state step on its own (clock reads at tile boundaries, or the
  slope against steps per tile at a fixed tile count).
- **ncu's hints on these kernels**: the divergence hint counts the single elected thread of producer and MMA warps;
  bank-conflict estimates can include asynchronous-copy traffic; occupancy hints ignore that these kernels run few
  warps on purpose; any hint about a role that waits anyway buys nothing.
- **Code generation**: role dispatch the compiler sees as warp-uniform (broadcast the warp index with `__shfl_sync`),
  else it inserts `BRA.DIV` / `WARPSYNC` into converged loops; single-thread operations under `elect.sync`, issued
  once in the SASS, not inside a loop over lanes; arrives that release another role placed right after the work they
  publish (ptxas may sink them below unrelated work after a register-budget change); per-role register budgets
  (`setmaxnreg`) when one role spills and another has spare registers.

## 4. Patterns: signal → cause → first fix

Rank by the time each can explain (bound it, §5), not by the sum of ncu's estimates.

| Pattern | Signal | Cause | First fix |
|---|---|---|---|
| Small grid | waves < 1, fewer CTAs than SMs | idle SMs for the whole kernel | split another dimension (split-K / split-KV, heads), smaller tiles, or a persistent kernel |
| Tail | `sm__cycles_active.max` ≫ avg, a slope at the end of the timeline, waves just above an integer | uneven per-CTA work, or a partial last wave | longest work first, split long items; change the CTA count or split only the last wave |
| Uncoalesced loads | sectors per request well above the ideal for the load width | scattered lane addresses | consecutive lanes on consecutive addresses; stage through shared memory; vector loads, TMA |
| Sparse stores | few useful bytes per stored sector | few lanes write | gather first, store contiguous vectors; stage the tile, TMA store |
| Memory latency | `long_scoreboard` on loads, DRAM well below peak, few eligible warps | too few loads in flight | more independent loads per warp, async copies, software pipelining |
| Matrix work off tensor cores | tensor pipe 0%, FMA busy, GEMM-shaped work | scalar FMAs | MMA instructions or a tensor-core library |
| Atomic contention | samples on `ATOM` / `RED` | many threads, few addresses | reduce in the warp, then the CTA, one atomic per CTA |
| Bank conflicts | excess shared wavefronts per instruction | lanes hit one bank | padding or a swizzled layout |
| Barrier overhead | many `barrier` samples after `BAR.SYNC` | uneven work between barriers | warp-level sync where enough; fewer phases; mbarriers between roles |
| Occupancy gap | achieved ≪ theoretical | tail, small grid, short kernel | fix that cause; raising the limit does nothing |
| Local memory | `LDL` / `STL`, `STACK` > 0 | spills, or runtime-indexed arrays | compile-time indices; `__launch_bounds__`; less live state; `setmaxnreg` per role |
| Unintended FP64 | FP64 pipe active in FP32 code | `double` literals or functions | `f` suffixes, float functions |
| No overlap | compute and DRAM timelines alternate | single-buffered loads | double-buffer, multi-stage pipeline |
| Divergence | threads per instruction ≪ 32, `BRA.DIV` | lanes take different paths | uniform paths, selects (not for elected-thread roles) |
| Dependency chain | `wait` / `short_scoreboard` lead, low issue, a recurrence | each step needs the last | split state across warps, keep it in registers or TMEM, bigger steps |
| Pipe or issue limit | a pipe or issue near peak, `math_pipe_throttle` | one pipe or issue oversubscribed | move work to an idle pipe, fewer instructions per result |
| Role pacing | most samples at mbarrier waits, tensor pipe below its floor | one role cannot keep up | find it with `--roles` (§3), then its own pattern |
| Instruction cache | `no_instructions`, misses per instruction above zero | hot code too large | unroll less, split cold paths into other kernels |
| Code moved | slower after a budget or unrelated change, arrives or spills moved | ptxas reordered or re-allocated | diff the SASS: arrive positions, `STACK`, `LDL` / `STL` |

## 5. After a change

- **Bound the gain first**: the theoretical limit of the main resource; removing the piece; a delay that does or does
  not show in the total (`SKILL.md` §4); a skeleton that keeps only synchronization and data movement.
- **One change per measurement**; changes rarely add up, so time their combination as its own arm. Compare two
  implementations per unit of work too (cycles and instructions per tile, the tensor pipe's share of active cycles).
- **Did the code change**: hash the SASS of both builds.
  ```bash
  sass_hash() { cuobjdump -sass "$1" | grep -E '^\s+/\*' | sed -E 's@/\*[0-9a-f]{4,}\*/@@' | md5sum; }
  ```
  Same hash: the same instructions (constants, inputs and launch can still differ). Different: look at what moved
  (scheduling, arrive positions, spills), not only opcode counts.
- **Time it** as `SKILL.md` §1–2 say, then **re-profile** with the same options and check the targeted counter:

  | Faster? | Counter moved? | Reading |
  |---|---|---|
  | yes | yes | keep it; the next profile has a new top finding |
  | no | yes | the mechanism worked but the target was off the critical path |
  | no | no | the change did not do what it meant: read the SASS |
  | yes | no | find out why (clock, power, cache state) before building on it |

- **Retest rejected changes when the critical path moves**: a change hidden behind another wait can win once that
  wait is gone. Keep each rejected change with its measurement and the reason it lost.
- **A synchronization change can be fast because it is wrong**: removing a fence or moving an arrive earlier can let a
  consumer run before its data is ready.

## 6. Numbers that disagree, and ncu's rules

- **ncu's duration differs from your timer**: ncu holds its own clock, flushes caches, serializes kernels, and a long
  replay can throttle a power-hungry kernel; zero or constant inputs draw less power. Use ncu for where time goes and
  your timer for how much.
- **Counters differ between runs**: a different clock (`--clock-control none` without your own lock lets the GPU
  choose); kernels that spin-wait execute a timing-dependent number of instructions; at a percent or less, duration
  and cycles can disagree in sign.
- **A metric is missing or `None`**: another GPU's or release's name (`metric-names.md`), a metric the collected
  sections lack (`--metrics` reaches it), or hardware the GPU does not have.
- **`Est. Speedup`**: a model's estimate. Estimates overlap (their sum can exceed 100%); small-grid estimates assume
  perfect spreading; bank-conflict estimates can count asynchronous-copy traffic; L2-compression estimates apply only
  to compressible data; an "uncoalesced" finding can be a cheap broadcast. Check each against the counters.
- **`sm__throughput` X%, good or bad?** Read compute and memory throughput together (§2, step 1): GEMM-like work should
  keep its tensor pipe busy; elementwise work is bounded by DRAM.

## 7. Python API and scripts

The scripts in `scripts/` read reports with `ncu_report`, the Python module in `<Nsight Compute>/extras/python`;
`scripts/ncu_utils.py` finds it from the `ncu` on PATH (`python3 scripts/ncu_utils.py` prints where). They need no
GPU and write their results to `--out` (default `./ncu-analysis`).

```bash
S=<this skill>/scripts
python3 $S/analyze_reports.py --report full.ncu-rep --tag v1 [--report v2.ncu-rep --tag v2]   # + comparison
python3 $S/extract_stall_hotspots.py --report full.ncu-rep --tag v1 [--binary <profiled binary>] [--roles roles.json]
python3 $S/plot_timeline.py --report full.ncu-rep --tag v1 [--list] [--metric REGEX]
```

| Output | Contents |
|---|---|
| `metrics_key_<tag>.txt` | derived values first (wave quantization, SM active cycles min / max over the average, SM active share of elapsed, tensor pipe inside active time, busiest pipes, stall shares, sectors per request, local memory, instruction-cache misses), then key metrics |
| `rules_<tag>.txt` | ncu's rule results, highest estimate first |
| `compare_<a>_vs_<b>.txt` | key metrics side by side |
| `stall_hotspots_<tag>.txt` | working vs waiting (per role with `--roles`), stall samples per source line, executions per line |
| `pm_timeline_<tag>.txt` | ASCII timelines per replay pass and stall reasons over time |

A report with several kernels gives one output per kernel (`<tag>.<i>_<function>`); `--kernel REGEX` keeps some.

Reading reports directly:

```python
import sys; sys.path.insert(0, "<this skill>/scripts")
import ncu_utils, ncu_report                                   # ncu_utils puts ncu_report on sys.path
report, actions = ncu_utils.select_actions("full.ncu-rep")     # keep `report` alive while using actions
a = actions[0]
ncu_utils.safe(a, "sm__throughput.avg.pct_of_peak_sustained_elapsed")   # None when absent
ncu_utils.per_pc_values(a, "smsp__pcsamp_warps_issue_stalled_long_scoreboard")   # [(pc, value)]
a.source_info(pc), a.sass_by_pc(pc)                            # innermost file:line; SASS text
ncu_utils.pm_series(a, "TPC.TriageCompute.sm__cycles_active.avg.per_cycle_elapsed")  # (timestamps_ns, values)
a.timed_warp_samples()                                         # stall reasons over time
ncu_utils.rule_speedups(a)                                     # rule results, highest estimate first
```

Names differ between GPUs and releases: read through `ncu_utils.safe` and filter `a.metric_names()` to discover them.
PM series are named `<UNIT>.<group>.<metric>`, not the `pmsampling:...` of older guides. `inline_chains(a, binary)`
returns `(chains, checked, mismatched)`: each PC's full inline chain (`nvdisasm -gi`), innermost first, and how many
sampled PCs' SASS matched the binary.
