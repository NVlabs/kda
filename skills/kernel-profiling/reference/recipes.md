# Recipes: code templates for the profiling method

When to read: `SKILL.md` names a recipe. Templates are CUDA C++ (`<cuda/ptx>` as shipped with CUDA 13).

Contents: 1. Fix the SM clock · 2. In-kernel stamps and spans · 3. Cost of one instruction variant · 4. Overlap test ·
5. Stall injection and the slope sweep

## 1. Fix the SM clock: direct lock, profiler-held lock, clock check, blocker timing

```bash
# Direct lock, where permitted (`sudo -n -l` lists what you may run)
nvidia-smi -i 0 --query-supported-clocks=graphics --format=csv,noheader | head   # clocks the card lists; a lock
                                                                                  # can top out below them: check
sudo -n nvidia-smi -i 0 -lgc 1500,1500             # min,max; plain nvidia-smi if allowed
trap 'sudo -n nvidia-smi -i 0 -rgc' EXIT            # always reset

# Profiler-held lock: one pass on the first kernel, then the process stays at base
ncu --clock-control base --cache-control none --launch-count 1 --metrics gpc__cycles_elapsed.max ./prog args
#   look for "- 1 pass" in ncu's output (the default sections take several passes and hold nothing);
#   `python driver.py` works the same way. The first kernel runs under the profiler: make it a warm-up.
#   The GPU stays at base while that process lives, for every process on it.

# A benchmark that times with CUPTI, at the held clock: a parent profiles one warm-up kernel and runs it as a child
ncu --clock-control base --cache-control none --launch-count 1 --metrics gpc__cycles_elapsed.max \
    --target-processes application-only python held.py
```

```python
# held.py: hold the clock for a child benchmark (ncu instruments only this process)
import subprocess, sys, torch
torch.ones(1, device="cuda").add_(1); torch.cuda.synchronize()     # the profiled warm-up kernel
sys.exit(subprocess.run(["bash", "bench.sh"]).returncode)          # runs at the held clock; record that it did
```

```cpp
#include <cuda/ptx>

// The SM clock a kernel actually sees, in MHz. Run it before and after the measurement, and on the side of a long
// one; nvidia-smi can disagree under load.
__global__ void sm_clock_mhz(double* mhz, long long cycles) {
  const long long c0 = clock64();
  const unsigned long long t0 = cuda::ptx::get_sreg_globaltimer();
  while (clock64() - c0 < cycles) {
  }
  const long long c1 = clock64();
  const unsigned long long t1 = cuda::ptx::get_sreg_globaltimer();
  if (threadIdx.x == 0) *mhz = double(c1 - c0) * 1e3 / double(t1 - t0);
}

// Under the profiler-held clock every launch costs tens of microseconds on the host, so events around launches
// measure the host. A blocker kernel queued first keeps the GPU busy while the host enqueues the timed launches;
// it must outlast the enqueue of the whole batch: time the batch's enqueue calls with a host clock in a dry run and
// add margin. Check that the GPU never waited for the host: stamp each replay's start and end in the kernel and look
// at the gap from one replay's end to the next one's start (in case 1, past about a thousand queued graph launches the
// GPU idled between them). A small per-launch residual remains: for kernels of a few microseconds, time inside the
// kernel instead.
__global__ void blocker(long long cycles) {
  const long long c0 = clock64();
  while (clock64() - c0 < cycles) {
  }
}

// batch_enqueue_us: host-clock time of the reps cudaGraphLaunch calls in a dry run; mhz: the in-kernel clock.
float graph_us_per_replay(cudaGraphExec_t g, cudaStream_t s, int reps, double batch_enqueue_us, double mhz) {
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  const double blocker_us = 2.0 * batch_enqueue_us + 1000.0;  // whole batch, with margin
  blocker<<<1, 1, 0, s>>>((long long)(blocker_us * mhz));
  cudaEventRecord(e0, s);
  for (int i = 0; i < reps; ++i) cudaGraphLaunch(g, s);
  cudaEventRecord(e1, s);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms * 1e3f / reps;  // includes the per-launch residual: compare variants the same way
}
```

## 2. In-kernel stamps and spans

```cpp
// Clock read ordered after `dep` (a loaded value, a barrier's result): the stamp depends on a test of dep, so an
// instruction that waits for dep issues first. Check in the SASS that the ISETP on dep comes right before the CS2R.
// `dep` must never equal 0xFFFFFFFF and must stay opaque to the compiler: masking it lets ptxas drop the test.
__device__ __forceinline__ long long clock_after(unsigned dep) {
  long long t = 0;
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0xFFFFFFFF; @p mov.u64 %0, %%clock64; }"
               : "+l"(t) : "r"(dep) : "memory");
  return t;
}

// Kernel span, first CTA start to last CTA end, in ns. Reset start = ~0ull, end = 0 before each run.
struct Span { unsigned long long start, end; };
__device__ __forceinline__ void span_begin(Span* s) {
  if (threadIdx.x == 0) atomicMin(&s->start, cuda::ptx::get_sreg_globaltimer());
}
__device__ __forceinline__ void span_end(Span* s) {
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(&s->end, cuda::ptx::get_sreg_globaltimer());
}
```

- `%globaltimer` advances in steps of 32 ns or more (256 ns seen, case 7): use it for spans of microseconds, `clock64()`
  for intervals.
- Keep stamps out of the hot loop and write them once at the end; keep a stamp branch warp-uniform, or reconverge
  (`__syncwarp()`) before warp-collective work that follows it.
- Compare the stamped build's total time with the unstamped one: the difference is the stamps' own cost.
- A compile-time early exit must come after the last handoff or cluster rendezvous other CTAs wait on, and keep the
  (Blackwell) tensor-memory teardown; an exit before a cluster rendezvous crashed (case 7).

## 3. Cost of one instruction variant

Time two queue depths and take the slope, so fixed issue and wait costs cancel; time one operation into an empty
queue for its latency. Measure the exact variant the kernel uses (operand location, shape, dtype, issue form).
`issue(i)` is any asynchronous operation (a bulk copy completing on an mbarrier, a tensor-core instruction) and
`wait_all` its completion wait; for synchronous instructions use independent chains and a final dependency instead.
`cuda::ptx` mbarrier functions take `uint64_t*`, not `unsigned long long*`.

```cpp
template <class Issue, class WaitAll>
__device__ double cycles_per_op(Issue issue, WaitAll wait_all, int q1, int q2) {
  const long long t0 = clock64();
  for (int i = 0; i < q1; ++i) issue(i);
  wait_all();
  const long long t1 = clock64();
  for (int i = 0; i < q2; ++i) issue(i);
  wait_all();
  const long long t2 = clock64();
  return double((t2 - t1) - (t1 - t0)) / double(q2 - q1);
}
```

- One CTA on an idle GPU, a warm-up pass first, median of several repeats; operands from runtime data in distinct
  registers or buffers; results consumed (for example stored under a predicate that is false at runtime).
- Read the SASS of the timed loop: the instruction appears as many times as you think, with no extra loop around it (an
  `if (threadIdx.x == 0)` region can wrap each asynchronous instruction in its own loop).
- Run it plain and at a fixed clock: SM-internal cycle counts should agree; if they do not, something leaves the SM.

## 4. Overlap test: alone vs together

```cpp
// mode 1: role A only; 2: role B only; 3: both. Warp w runs on SM sub-partition w % 4: place B warps deliberately.
__global__ void __launch_bounds__(384, 1) overlap_test(int mode, int iters_a, int iters_b, long long* out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const long long t0 = clock64();
  if (warp == 0 && (mode & 1)) {
    role_a(iters_a);  // e.g. the tensor-core issue loop, waits included
  } else if (warp >= 4 && (mode & 2)) {
    role_b(iters_b);  // e.g. FMA / special-function / conversion / tensor-memory loads, result consumed
  }
  const long long t1 = clock64();
  if (lane == 0) { out[2 * warp] = t0; out[2 * warp + 1] = t1; }
}
```

1. Calibrate `iters_b` so that B alone takes about as long as A alone.
2. Report A× and B× (together ÷ alone, from each role's own stamps), together ÷ max(alone) and together ÷ sum(alone).
   ≈ max: they overlap; ≈ sum: they serialize; between: contention. Aggregate speedup = (alone A + alone B) ÷ the
   together span: 1 = serial, 2 = full overlap. Report both roles' slowdowns: one role can stay at ×1.00 while the
   other doubles.
3. If they contend, change one thing at a time: the instruction kind, how many B warps share A's sub-partition, B's
   issue rate, whether A has work queued in advance. The variable that moves the slowdown names the resource.

## 5. Stall injection and the slope sweep

```cpp
// Every injection point is compiled into one build; the cycles to spin at each point come from device memory, read
// once at entry, so one SASS serves every (point, N) and one captured graph replays them all.
constexpr int kStallPoints = 8;
__device__ int g_stall[kStallPoints];  // cudaMemcpyToSymbol before each timed batch; all zero = no injection

#define STALL_LOAD() \
  int stall_n_[kStallPoints]; \
  _Pragma("unroll") for (int i_ = 0; i_ < kStallPoints; ++i_) stall_n_[i_] = g_stall[i_]
#define STALL(id) \
  do { \
    if (stall_n_[id] > 0) { \
      const long long c0_ = clock64(); \
      while (clock64() - c0_ < stall_n_[id]) { \
      } \
    } \
  } while (0)

// Use: STALL_LOAD(); at kernel entry, then STALL(0) after the producer's empty-slot wait, STALL(1) after the
// consumer's full-slot wait, STALL(2) after the epilogue releases its buffer, ... one point per role and phase.
```

Sweep, one point at a time, the others at 0:

```python
# Placeholders: points (your injection ids), median_kernel_cycles(p, n) (set g_stall[p] = n, replay, median of the
# timed runs in cycles), d[p][n] (measured delay per visit) and runs_on_chain[p] (visits on the critical chain).
Ns = [0, 100, 200, 400, 800]                         # cycles per execution of the point
for p in points:
    T = [median_kernel_cycles(p, n) for n in Ns]     # span_ns x MHz / 1000, MHz measured in this workload
    for (n0, t0), (n1, t1) in zip(zip(Ns, T), zip(Ns[1:], T[1:])):
        slope = (t1 - t0) / ((d[p][n1] - d[p][n0]) * runs_on_chain[p])  # d: measured delay per visit at each N
        print(p, f"{n0}-{n1}", round(slope, 2))      # ~1 critical, ~0 slack; > 1 the delay propagates
```

- Compare the injected build at N = 0 with the original kernel: that difference is the cost of the injection code.
  Compare injected builds only with each other.
- `d[p][n]`: the delay one visit really adds at setting n (time the spin with `clock64()` around it once): the spin
  overshoots n, and n = 0 skips its entry cost, so do not use n itself. Check this before reading a slope above 1 as
  propagation.
- `runs_on_chain`: count the point's executions along the critical chain, not per CTA in general: a point skipped in a
  prologue (for example the first ring lap) runs fewer times, and with several waves per SM the chain spans all of them;
  or launch one wave only.
