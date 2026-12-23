// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// mma_cost_lowbit.cu: cost of every tcgen05.mma kind on GB300 (sm_103a). Extends mma_cost.cu
// (kind::f16 BF16 only) to tf32, f8f6f4 (e4m3, e2m3, e3m2, e2m1), mxf8f6f4, mxf4, mxf4nvf4 (block16 /
// block32, K = 64 and the sm_103a K = 96 form). kind::i8 does not assemble for sm_103a (see i8_probe.cu).
//
// Every MMA has M = 128 rows per CTA: cta_group::1 is M = 128 on one CTA, cta_group::2 is M = 256 over a 2-CTA
// cluster (each CTA holds 128 rows of A and D and N/2 rows of B). A comes from shared memory (a=smem) or tensor
// memory (a=tmem); B always from shared memory; scale factors from tensor memory. One CTA (or one cluster) on the
// GPU, issue by elect.sync in a converged warp. Operands: K-major, 128B swizzle. A "stage" is 8 consecutive
// K-steps (8 MMAs; 256 B per row, or 384 B for K = 96, which reads 48 B per row and uses the sm_103a absolute-LBO
// descriptor mode to continue into the next 128 B buffer, as CUTLASS SM103 does). The correctness check issues
// the 8 steps once; the timed loops issue steps 0-3 twice per stage so every operand stays in a uniform register
// (for K = 96, step 2 is the one that wraps into the next buffer, 1 in 4 as in the full 8-step pattern).
//
// Output lines (all cycle counts are SM cycles of the issuing warp, clock64):
//   C ... : correctness of one 8-step tile against a double-precision host reference with the documented layouts
//           and scale application. sf=st: scale factors written with tcgen05.st; sf=cp: tensor-memory scale
//           factors first zeroed, then loaded by tcgen05.cp per stage (the timed sfcp path). rel = max|D - ref| /
//           max|ref|; bad = elements with |D - ref| > 1e-3 max|ref|.
//   T ... : timing. mode=mma: MMAs only; mode=mma+sfcp: per stage, tcgen05.cp of the stage's SFA and SFB
//           (32x128b.warpx4, 512 B each, compile-time count cps_per_stage) before its 8 MMAs, into the tensor
//           memory the MMAs read (one scale-factor buffer, as CUTLASS SM100 / SM103 do); mode=cp: the same copies
//           without MMAs; mode=mma+sfcp_dummy (A smem only): as mma+sfcp but every copy goes to 4 columns no MMA
//           reads, i.e. the same traffic without a tensor-memory dependence on the MMAs.
//     lat    : clock64; one MMA; tcgen05.commit -> mbarrier; try_wait loop; clock64   (queue empty before)
//     commit : same without the MMA (floor of the commit / mbarrier round trip)
//     issue4 : clock64 around issuing 4 MMAs into an empty queue (no wait)
//     cyc    : slope of (Q MMAs + commit + wait) between Q = 64 and Q = 320, one accumulator, median [min-max] of 9
//              (mode=cp: cycles per tcgen05.cp, same slope)
//     smemB  : shared-memory operand bytes read per MMA per SM: A (a=smem: 128 rows x K bytes) + B (N or N/2 rows
//              x K bytes); the sfcp modes add the copied scale-factor bytes per MMA
//     macs   : multiply-accumulates per MMA per SM (128 x N x K)
//   P ... : full GPU: one CTA per SM (cta_group::2: 2-CTA clusters whose leader issues) runs the kind back to back at
//           N = 256, A from smem, for the given time; in-kernel clock (clock64 / %globaltimer) in 100 ms windows.
//
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -o mma_cost_lowbit mma_cost_lowbit.cu
//        (B200 / GB200: compute_100a,code=sm_100a; the K = 96 kinds are then skipped)
// Run:   ./mma_cost_lowbit list | sweep <kind> smem|tmem | peak <kind>|all [ms]   (peak: 1 to 10,229 ms)
// Recorded GB300 output: recorded/mma_cost_lowbit_sweep.out, _peak.out. Since then the timed loops start with one
// non-accumulating MMA, a failed check skips timing and exits 1, peak refuses runs longer than its sampler, the
// 4-MMA timer reads the issuing lane, one lane stores each result, the sampler's end flag is an atomic, and peak
// prints the issuing SMs of paired runs (half the CTAs). A recheck of bf16 and mxf4nvf4.b16.k96 gave the recorded
// cycles.
#include "micro.cuh"
#include <cuda/atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <chrono>
#include <ctime>
#include <type_traits>

constexpr int kSteps = 8;  // MMAs (K steps) per stage
constexpr int kReps = 9;
constexpr int kQ1 = 64, kQ2 = 320;
constexpr int kOut = 5 * kReps;
// tensor-memory columns (512 allocated): D 0..255 | A 256..351 | SFA 352..399 | SFB 400..495
constexpr uint32_t COL_D = 0, COL_A = 256, COL_SFA = 352, COL_SFB = 400;
constexpr int SFA_COLS = 48, SFB_COLS = 96;
constexpr int kMaxSamp = 1024;

struct Params {
  const uint8_t* a_img;  // smem images, per CTA (rank r at + r * bytes)
  const uint8_t* b_img;
  const uint8_t* sf_img;  // scale factors staged in smem for tcgen05.cp: [SFA chunks][SFB chunks], 512 B each
  const uint32_t* at_img;  // tensor-memory images [cta][128 lanes][cols]
  const uint32_t* sfa_img;
  const uint32_t* sfb_img;
  int a_bytes, b_bytes, sf_bytes, a_cols;
  int scaled, N, mode, use_cp, n_cpa, n_cpb, lbo_abs;
  uint32_t idesc[kSteps];
  uint32_t a_off[kSteps], a_nxt[kSteps], b_off[kSteps], b_nxt[kSteps];  // byte offsets in the A / B regions
  uint32_t at_col[kSteps], sfa_tm[kSteps], sfb_tm[kSteps];             // tensor-memory offsets (sf id in 30-31)
  float* d_out;
  long long* t_out;
};

// ------------------------------------------------------------------------------------------------ device
template <bool A_TMEM, bool CG2>
DEVI void setup(const Params& p, uint8_t* sm, uint32_t* tsh, uint64_t* bars, int nbars, bool poison_sf) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t rank = CG2 ? cluster_ctarank() : 0;
  auto copy = [&](uint8_t* dst, const uint8_t* src, int bytes) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) d[i] = s[i];
  };
  copy(sm, p.a_img + (size_t)rank * p.a_bytes, p.a_bytes);
  copy(sm + p.a_bytes, p.b_img + (size_t)rank * p.b_bytes, p.b_bytes);
  if (p.sf_bytes) copy(sm + p.a_bytes + p.b_bytes, p.sf_img + (size_t)rank * p.sf_bytes, p.sf_bytes);
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    for (int i = 0; i < nbars; ++i) mbar_init(&bars[i], 1);
    fence_barrier_init();
  }
  if (warp == 0) {
    if (CG2) {
      tmem_alloc_2cta(tsh, 512);
      tmem_relinquish_2cta();
    } else {
      tmem_alloc(tsh, 512);
      tmem_relinquish();
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = *tsh;
  const uint32_t lane_base = tbase + ((uint32_t)(32 * warp) << 16);  // warp w owns lanes 32w..32w+31
  const int row = 32 * warp + lane;
  auto st_img = [&](const uint32_t* img, int cols, uint32_t col0, bool zero) {
    const uint32_t* src = img + ((size_t)rank * 128 + row) * cols;
    for (int c = 0; c < cols; c += 8) {
      uint32_t r[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) r[i] = zero ? 0u : src[c + i];
      tmem_st8(lane_base + col0 + c, r);
    }
  };
  if (A_TMEM) st_img(p.at_img, p.a_cols, COL_A, false);
  if (p.scaled) {
    st_img(p.sfa_img, SFA_COLS, COL_SFA, poison_sf);
    st_img(p.sfb_img, SFB_COLS, COL_SFB, poison_sf);
  }
  tmem_st_wait();
  tc_fence_before();
  if (CG2) cluster_sync();
  else __syncthreads();
  tc_fence_after();
}

template <bool CG2>
DEVI void teardown(uint32_t tbase) {
  tc_fence_before();
  if (CG2) cluster_sync();
  else __syncthreads();
  tc_fence_after();
  if ((threadIdx.x >> 5) == 0) {
    if (CG2) tmem_dealloc_2cta(tbase, 512);
    else tmem_dealloc(tbase, 512);
  }
}

// Per-step operands of the issuing thread (descriptors built from the host-side offsets). The timed loops keep
// NS = 4 steps (steps 0-3, issued twice per 8-MMA stage) so that all operands stay in uniform registers; 8 steps
// need more than the 63 uniform registers and ptxas then adds about 6 R2UR moves per MMA. The correctness check
// issues all 8 steps once.
template <int NS>
struct StepRegs {
  uint64_t ad[NS], bd[NS];
  uint32_t at[NS], sfa[NS], sfb[NS], id[NS];
};
template <int NS>
DEVI void make_steps(const Params& p, uint32_t sa, uint32_t sb, uint32_t tbase, StepRegs<NS>& r) {
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    r.ad[s] = make_sdesc_sw128_lbo(sa + p.a_off[s], sa + p.a_nxt[s], p.lbo_abs);
    r.bd[s] = make_sdesc_sw128_lbo(sb + p.b_off[s], sb + p.b_nxt[s], p.lbo_abs);
    r.at[s] = tbase + COL_A + p.at_col[s];
    r.sfa[s] = tbase + p.sfa_tm[s];
    r.sfb[s] = tbase + p.sfb_tm[s];
    // through a shuffle: ptxas would otherwise reload the instruction descriptor from the constant bank inside the
    // issue loop, and the first MMA of every stage would wait for that load
    r.id[s] = __shfl_sync(0xffffffffu, p.idesc[s], 0);
  }
}
#define ISSUE(s, acc) \
  mma_any<PK, A_TMEM, CG2>(tbase + COL_D, R.ad[s], R.at[s], R.bd[s], R.id[s], R.sfa[s], R.sfb[s], acc)
#define ISSUE_STAGE() \
  _Pragma("unroll") for (int s_ = 0; s_ < kSteps; ++s_) ISSUE(s_ % 4, 1u)

// One stage of scale-factor copies: SFA chunk g -> columns COL_SFA + 4g; SFB chunk i -> COL_SFB + 4i (smem chunks
// are consecutive 512 B). Runtime counts (unrolled to the largest, 12 SFA + 24 SFB, predicated): used by the
// correctness check only.
template <bool CG2>
DEVI void sf_copies(uint32_t tbase, uint64_t cpd, int n_cpa, int n_cpb) {
#pragma unroll
  for (int g = 0; g < 12; ++g) {
    if (g < n_cpa) {
      if (CG2) tmem_cp_32x128_x4_2cta(tbase + COL_SFA + 4 * g, cpd + 32 * g);
      else tmem_cp_32x128_x4(tbase + COL_SFA + 4 * g, cpd + 32 * g);
    }
  }
  const uint64_t cpb = cpd + 32 * n_cpa;
#pragma unroll
  for (int g = 0; g < 24; ++g) {
    if (g < n_cpb) {
      if (CG2) tmem_cp_32x128_x4_2cta(tbase + COL_SFB + 4 * g, cpb + 32 * g);
      else tmem_cp_32x128_x4(tbase + COL_SFB + 4 * g, cpb + 32 * g);
    }
  }
}

// The timed loops issue the copies with compile-time counts (NA SFA + NB SFB copies, unrolled), as a kernel would.
// dummy = true sends every copy to columns COL_A..COL_A+3, which no MMA reads (A from smem): same smem traffic and
// issue pattern, but no tensor-memory location shared with the MMAs.
template <bool CG2, int NA, int NB>
DEVI void sf_copies_n(uint32_t tbase, uint64_t cpd, bool dummy) {
#pragma unroll
  for (int g = 0; g < NA; ++g) {
    const uint32_t dst = tbase + (dummy ? COL_A : COL_SFA + 4 * g);
    if (CG2) tmem_cp_32x128_x4_2cta(dst, cpd + 32 * g);
    else tmem_cp_32x128_x4(dst, cpd + 32 * g);
  }
#pragma unroll
  for (int g = 0; g < NB; ++g) {
    const uint32_t dst = tbase + (dummy ? COL_A : COL_SFB + 4 * g);
    if (CG2) tmem_cp_32x128_x4_2cta(dst, cpd + 32 * (NA + g));
    else tmem_cp_32x128_x4(dst, cpd + 32 * (NA + g));
  }
}
template <int V>
using IC = std::integral_constant<int, V>;
// (SFA, SFB) copies per stage: 4 SF bytes per row per copy group; SFB doubles for N > 128.
template <int PK, class F>
DEVI void dispatch_cp(int na, int nb, F&& f) {
  if constexpr (PK == PK_MXF8F6F4) {  // K = 32, block32: 8 SF per row per stage
    if (nb == 4) f(IC<2>{}, IC<4>{});
    else f(IC<2>{}, IC<2>{});
  } else if constexpr (PK == PK_MXF4 || PK == PK_NVF4_B32) {  // block32: K = 64 -> 16, K = 96 -> 24 SF per row
    if (na == 6) {
      if (nb == 12) f(IC<6>{}, IC<12>{});
      else f(IC<6>{}, IC<6>{});
    } else {
      if (nb == 8) f(IC<4>{}, IC<8>{});
      else f(IC<4>{}, IC<4>{});
    }
  } else if constexpr (PK == PK_NVF4_B16) {  // block16: K = 64 -> 32, K = 96 -> 48 SF per row
    if (na == 12) {
      if (nb == 24) f(IC<12>{}, IC<24>{});
      else f(IC<12>{}, IC<12>{});
    } else {
      if (nb == 16) f(IC<8>{}, IC<16>{});
      else f(IC<8>{}, IC<8>{});
    }
  } else {
    f(IC<0>{}, IC<0>{});
  }
}

template <int PK, bool A_TMEM, bool CG2>
__global__ void __launch_bounds__(128, 1) k_mma(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bar;
  __shared__ uint32_t tsh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t rank = CG2 ? cluster_ctarank() : 0;
  setup<A_TMEM, CG2>(p, sm, &tsh, &bar, 1, p.mode == 0 && p.use_cp);
  // broadcast through a shuffle so ptxas knows these are warp-uniform and keeps the descriptors in uniform registers
  const uint32_t tbase = __shfl_sync(0xffffffffu, tsh, 0);

  if (warp == 0 && rank == 0) {
    const uint32_t sa = __shfl_sync(0xffffffffu, smem_u32(sm), 0), sb = sa + p.a_bytes, ssf = sb + p.b_bytes;
    const uint64_t cpd = make_sdesc_cp(ssf);
    const int n_cpa = __shfl_sync(0xffffffffu, p.n_cpa, 0), n_cpb = __shfl_sync(0xffffffffu, p.n_cpb, 0);
    if (p.mode == 0) {  // correctness: one stage of 8 distinct steps, the first MMA overwrites D
      StepRegs<kSteps> R;
      make_steps(p, sa, sb, tbase, R);
      if (elect_one()) {
        if (p.use_cp) sf_copies<CG2>(tbase, cpd, n_cpa, n_cpb);
#pragma unroll
        for (int s = 0; s < kSteps; ++s) ISSUE(s, s > 0 ? 1u : 0u);
        if (CG2) mma_commit_2cta(&bar, 3);
        else mma_commit(&bar);
      }
      __syncwarp();
    } else dispatch_cp<PK>(n_cpa, n_cpb, [&](auto na_c, auto nb_c) {
      constexpr int NA = decltype(na_c)::value, NB = decltype(nb_c)::value;
      StepRegs<4> R;
      make_steps(p, sa, sb, tbase, R);
      uint32_t ph = 0;
      auto wait = [&]() {
        mbar_wait(&bar, ph);
        ph ^= 1;
      };
      auto commit = [&]() {
        if (elect_one()) {
          if (CG2) mma_commit_2cta(&bar, 1);
          else mma_commit(&bar);
        }
        __syncwarp();
      };
      const int mode = p.mode;
      auto issue_q = [&](int q) {  // q MMAs = q / 8 stages
        if (mode == 1) {  // MMAs only
#pragma unroll 1
          for (int i = 0; i < q; i += kSteps) {
            if (elect_one()) { ISSUE_STAGE(); }
            __syncwarp();
          }
        } else if (mode == 2 || mode == 4) {  // per stage: the stage's SF copies, then its 8 MMAs
          const bool dummy = mode == 4;
#pragma unroll 1
          for (int i = 0; i < q; i += kSteps) {
            if (elect_one()) {
              sf_copies_n<CG2, NA, NB>(tbase, cpd, dummy);
              ISSUE_STAGE();
            }
            __syncwarp();
          }
        } else {  // mode 3: copies only
#pragma unroll 1
          for (int i = 0; i < q; i += kSteps) {
            if (elect_one()) sf_copies_n<CG2, NA, NB>(tbase, cpd, false);
            __syncwarp();
          }
        }
      };
      long long* o = p.t_out;
      if (elect_one()) ISSUE(0, 0u);  // a defined accumulator: the first MMA overwrites D
      __syncwarp();
      issue_q(64);  // warm-up
      commit();
      wait();
#pragma unroll 1
      for (int r = 0; r < kReps; ++r) {  // latency of one MMA
        long long t0 = clock64();
        if (elect_one()) ISSUE(0, 1u);
        __syncwarp();
        commit();
        wait();
        long long t1 = clock64();
        if (lane == 0) o[r] = t1 - t0;
      }
#pragma unroll 1
      for (int r = 0; r < kReps; ++r) {  // commit round trip with nothing queued
        long long t0 = clock64();
        commit();
        wait();
        long long t1 = clock64();
        if (lane == 0) o[kReps + r] = t1 - t0;
      }
#pragma unroll 1
      for (int r = 0; r < kReps; ++r) {  // issue cost of 4 MMAs into an empty queue
        long long t0 = clock64(), t1 = t0;
        const bool me = elect_one();
        if (me) {
          ISSUE(0, 1u);
          ISSUE(1, 1u);
          ISSUE(2, 1u);
          ISSUE(3, 1u);
          t1 = clock64();
        }
        __syncwarp();
        commit();
        wait();
        if (me) o[2 * kReps + r] = t1 - t0;  // the issuing lane's own interval
      }
#pragma unroll 1
      for (int r = 0; r < kReps; ++r) {  // deep queue: Q1 and Q2
        long long t0 = clock64();
        issue_q(kQ1);
        commit();
        wait();
        long long t1 = clock64();
        issue_q(kQ2);
        commit();
        wait();
        long long t2 = clock64();
        if (lane == 0) {
          o[3 * kReps + r] = t1 - t0;
          o[4 * kReps + r] = t2 - t1;
        }
      }
    });
  }
  if (p.mode == 0) {  // both CTAs: wait for the MMAs (commit multicast to both barriers), then read D
    if (warp == 0) mbar_wait(&bar, 0);
    __syncthreads();
    tc_fence_after();
    const int row = 32 * warp + lane;
    float* out = p.d_out + ((size_t)rank * 128 + row) * p.N;
    for (int c = 0; c < p.N; c += 32) {
      uint32_t r[32];
      tmem_ld32(tbase + ((uint32_t)(32 * warp) << 16) + COL_D + c, r);
      tmem_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; ++i) out[c + i] = __uint_as_float(r[i]);
    }
  }
  teardown<CG2>(tbase);
}

// Full-GPU peak: warp 0 of every (leader) CTA issues stages back to back, 64 MMAs per commit, 64-128 queued;
// warp 1 lane 0 samples (globaltimer, clock64) every samp_ns.
template <int PK, bool CG2>
__global__ void __launch_bounds__(128, 1)
    k_peak(const __grid_constant__ Params p, ulonglong2* samp, int* nsamp, unsigned long long* nmma, uint64_t run_ns,
           uint64_t samp_ns) {
  constexpr bool A_TMEM = false;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bars[2];
  __shared__ uint32_t tsh;
  __shared__ int done_flag;
  cuda::atomic_ref<int, cuda::thread_scope_block> done(done_flag);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t rank = CG2 ? cluster_ctarank() : 0;
  if (threadIdx.x == 0) done.store(0, cuda::memory_order_relaxed);
  setup<A_TMEM, CG2>(p, sm, &tsh, bars, 2, false);
  const uint32_t tbase = __shfl_sync(0xffffffffu, tsh, 0);
  if (warp == 0 && rank == 0) {
    const uint32_t sa = __shfl_sync(0xffffffffu, smem_u32(sm), 0), sb = sa + p.a_bytes;
    StepRegs<4> R;
    make_steps(p, sa, sb, tbase, R);
    if (elect_one()) ISSUE(0, 0u);  // a defined accumulator: the first MMA overwrites D
    __syncwarp();
    const uint64_t g0 = gtimer();
    unsigned long long n = 0;
    uint32_t ph0 = 0, ph1 = 0;
    int b = 0;
    bool first = true;
    for (;;) {
#pragma unroll 1
      for (int i = 0; i < 8; ++i) {
        if (elect_one()) { ISSUE_STAGE(); }
        __syncwarp();
      }
      n += 8 * kSteps;
      if (elect_one()) {
        if (CG2) mma_commit_2cta(&bars[b], 1);
        else mma_commit(&bars[b]);
      }
      __syncwarp();
      if (!first) {  // wait for the previous batch
        if (b) { mbar_wait(&bars[0], ph0); ph0 ^= 1; }
        else { mbar_wait(&bars[1], ph1); ph1 ^= 1; }
      }
      first = false;
      b ^= 1;
      if (gtimer() - g0 > run_ns) break;
    }
    if (b) mbar_wait(&bars[0], ph0);
    else mbar_wait(&bars[1], ph1);
    if (lane == 0) {
      nmma[blockIdx.x] = n;
      done.store(1, cuda::memory_order_release);
    }
    __syncwarp();
  } else if (warp == 1 && lane == 0 && rank == 0) {
    int k = 0;
    uint64_t next = gtimer();
    while (!done.load(cuda::memory_order_acquire) && k < kMaxSamp - 1) {
      uint64_t t = gtimer();
      if (t >= next) {
        long long c = clock64();
        samp[(size_t)blockIdx.x * kMaxSamp + k++] = make_ulonglong2(t, (unsigned long long)c);
        next = t + samp_ns;
      }
      __nanosleep(2000);
    }
    // the last sample marks the end of the run, even with every slot used
    while (!done.load(cuda::memory_order_acquire)) __nanosleep(2000);
    samp[(size_t)blockIdx.x * kMaxSamp + k++] = make_ulonglong2(gtimer(), (unsigned long long)clock64());
    nsamp[blockIdx.x] = k;
  }
  teardown<CG2>(tbase);
}

// ------------------------------------------------------------------------------------------------ host: kinds
enum EType { E_BF16, E_TF32, E_E4M3, E_E2M3, E_E3M2, E_E2M1, E_E2M1_PK };
struct KindDef {
  const char* name;
  const char* ptx;  // PTX kind qualifier as issued
  int pk;
  int K;      // elements per MMA
  int kb;     // bytes per row per MMA, shared memory and tensor memory (A)
  int et;     // element type of A and B
  int code;   // atype / btype field
  int scaled; // block-scaled kind
  int vs;     // elements per scale factor
  int sft;    // scale type field: UE8M0 = 1, UE4M3 = 0
  int k96;    // K = 96 (idesc bit 31, absolute-LBO descriptors)
};
static const KindDef kKinds[] = {
    {"bf16", "kind::f16", PK_F16, 16, 32, E_BF16, 1, 0, 0, 0, 0},
    {"tf32", "kind::tf32", PK_TF32, 8, 32, E_TF32, 2, 0, 0, 0, 0},
    {"f8f6f4.e4m3", "kind::f8f6f4", PK_F8F6F4, 32, 32, E_E4M3, 0, 0, 0, 0, 0},
    {"f8f6f4.e2m3", "kind::f8f6f4", PK_F8F6F4, 32, 32, E_E2M3, 3, 0, 0, 0, 0},
    {"f8f6f4.e3m2", "kind::f8f6f4", PK_F8F6F4, 32, 32, E_E3M2, 4, 0, 0, 0, 0},
    {"f8f6f4.e2m1", "kind::f8f6f4", PK_F8F6F4, 32, 32, E_E2M1, 5, 0, 0, 0, 0},
    {"mxf8f6f4.e4m3", "kind::mxf8f6f4.block_scale.block32 (ue8m0)", PK_MXF8F6F4, 32, 32, E_E4M3, 0, 1, 32, 1, 0},
    {"mxf4.k64", "kind::mxf4.block_scale.block32 (ue8m0)", PK_MXF4, 64, 32, E_E2M1_PK, 1, 1, 32, 1, 0},
    {"mxf4nvf4.b16.k64", "kind::mxf4nvf4.block_scale.block16 (ue4m3)", PK_NVF4_B16, 64, 32, E_E2M1_PK, 1, 1, 16, 0, 0},
    {"mxf4nvf4.b32.k64", "kind::mxf4nvf4.block_scale.block32 (ue8m0)", PK_NVF4_B32, 64, 32, E_E2M1_PK, 1, 1, 32, 1, 0},
    {"mxf4.k96", "kind::mxf4.block_scale.block32 (ue8m0), K=96", PK_MXF4, 96, 48, E_E2M1_PK, 1, 1, 32, 1, 1},
    {"mxf4nvf4.b16.k96", "kind::mxf4nvf4.block_scale.block16 (ue4m3), K=96", PK_NVF4_B16, 96, 48, E_E2M1_PK,
     1, 1, 16, 0, 1},
    {"mxf4nvf4.b32.k96", "kind::mxf4nvf4.block_scale.block32 (ue8m0), K=96", PK_NVF4_B32, 96, 48, E_E2M1_PK,
     1, 1, 32, 1, 1},
};
constexpr int kNumKinds = sizeof(kKinds) / sizeof(kKinds[0]);

struct Rng {
  uint64_t s;
  uint32_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) >> 16);
  }
};
static uint32_t gen_code(int et, Rng& r) {
  uint32_t x = r.next();
  switch (et) {
    case E_BF16: return (x & 0x8000) | ((126 + ((x >> 7) & 1)) << 7) | (x & 0x7F);  // +-[0.5, 2)
    case E_TF32: return ((x & 1) << 31) | ((126u + ((x >> 1) & 1)) << 23) | (((x >> 2) & 0x3FF) << 13);
    case E_E4M3: { uint32_t c = x & 0xFF; return ((c & 0x7F) == 0x7F) ? (c ^ 1) : c; }  // no NaN
    case E_E2M3: case E_E3M2: return x & 0x3F;
    default: return x & 0xF;  // e2m1
  }
}
static double dec_e4m3(uint32_t c) {
  int s = (c >> 7) & 1, e = (c >> 3) & 15, m = c & 7;
  double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
  return s ? -v : v;
}
static double decode(int et, uint32_t c) {
  switch (et) {
    case E_BF16: { uint32_t u = c << 16; float f; memcpy(&f, &u, 4); return f; }
    case E_TF32: { float f; memcpy(&f, &c, 4); return f; }
    case E_E4M3: return dec_e4m3(c);
    case E_E2M3: {
      int s = (c >> 5) & 1, e = (c >> 3) & 3, m = c & 7;
      double v = e ? std::ldexp(1.0 + m / 8.0, e - 1) : m / 8.0;
      return s ? -v : v;
    }
    case E_E3M2: {
      int s = (c >> 5) & 1, e = (c >> 2) & 7, m = c & 3;
      double v = e ? std::ldexp(1.0 + m / 4.0, e - 3) : std::ldexp(m / 4.0, -2);
      return s ? -v : v;
    }
    default: {
      int s = (c >> 3) & 1, e = (c >> 1) & 3, m = c & 1;
      double v = e ? std::ldexp(1.0 + m / 2.0, e - 1) : m * 0.5;
      return s ? -v : v;
    }
  }
}
static uint32_t gen_sf(int sft, Rng& r) {  // ue8m0: 2^-3..2^3; ue4m3: exponent field 5..9 with any mantissa
  uint32_t x = r.next();
  return sft == 1 ? 124 + x % 7 : (((5 + x % 5) << 3) | ((x >> 8) & 7));
}
static double dec_sf(int sft, uint32_t c) { return sft == 1 ? std::ldexp(1.0, (int)c - 127) : dec_e4m3(c & 0x7F); }

// Element k (0..8K-1) of a K-major row in shared memory (logical row bytes before swizzling).
static void smem_put(uint8_t* row, int k, uint32_t c, int et) {
  switch (et) {
    case E_BF16: row[2 * k] = c & 0xFF; row[2 * k + 1] = c >> 8; break;
    case E_TF32: memcpy(row + 4 * k, &c, 4); break;
    case E_E4M3: row[k] = (uint8_t)c; break;
    case E_E2M3: case E_E3M2: {  // 16 six-bit elements packed in 12 B, then 4 B padding (16 B per group)
      int g = k / 16, i = k % 16;
      for (int t = 0; t < 6; ++t) {
        int bit = 6 * i + t;
        row[16 * g + bit / 8] |= ((c >> t) & 1) << (bit % 8);
      }
      break;
    }
    case E_E2M1: { int g = k / 16, i = k % 16; row[16 * g + i / 2] |= c << (4 * (i % 2)); break; }  // 8 B + 8 B pad
    default: row[k / 2] |= c << (4 * (k % 2)); break;  // packed, two per byte
  }
}
// Element kk (0..K-1) of one MMA's A row in tensor memory (bytes within the step's columns).
static void tmem_put(uint8_t* step, int kk, uint32_t c, int et) {
  switch (et) {
    case E_BF16: step[2 * kk] = c & 0xFF; step[2 * kk + 1] = c >> 8; break;
    case E_TF32: memcpy(step + 4 * kk, &c, 4); break;
    case E_E4M3: case E_E2M3: case E_E3M2: step[kk] = (uint8_t)c; break;  // 8-bit containers, fp6 in bits 5:0
    case E_E2M1: step[kk] = (uint8_t)(c << 2); break;                     // fp4 in bits 5:2 of a byte
    default: step[kk / 2] |= c << (4 * (kk % 2)); break;                   // mxf4: two per byte
  }
}
static uint32_t make_idesc(const KindDef& kd, int M, int N, int sfid) {
  uint32_t d = 0;
  d |= (uint32_t)kd.code << 7 | (uint32_t)kd.code << 10;
  d |= (uint32_t)(N >> 3) << 17;
  if (!kd.scaled) {
    d |= 1u << 4;                     // D = F32
    d |= (uint32_t)(M >> 4) << 24;
  } else {
    d |= (uint32_t)sfid << 4;         // B scale-factor ID
    d |= (uint32_t)kd.sft << 23;      // scale type
    d |= (uint32_t)(M >> 7) << 27;
    d |= (uint32_t)sfid << 29;        // A scale-factor ID
    if (kd.k96) d |= 1u << 31;
  }
  return d;
}

struct Build {
  int ncta, Mt, N, Nc, Ktot, kbtot, G, H;
  std::vector<uint8_t> a_img, b_img, sf_img;
  std::vector<uint32_t> at_img, sfa_img, sfb_img;
  std::vector<double> ref;
  Params p;
};
static Build build(const KindDef& kd, int N, bool cg2, uint64_t seed) {
  Build B;
  B.ncta = cg2 ? 2 : 1;
  B.Mt = 128 * B.ncta;
  B.N = N;
  B.Nc = N / B.ncta;
  B.Ktot = kSteps * kd.K;
  B.kbtot = kSteps * kd.kb;
  const int Mt = B.Mt, Ktot = B.Ktot, kbtot = B.kbtot, Nc = B.Nc;
  Rng r{seed};
  std::vector<uint32_t> ac((size_t)Mt * Ktot), bc((size_t)N * Ktot);
  for (auto& c : ac) c = gen_code(kd.et, r);
  for (auto& c : bc) c = gen_code(kd.et, r);
  const int nsf = kd.scaled ? Ktot / kd.vs : 0;
  std::vector<uint32_t> sac((size_t)Mt * nsf), sbc((size_t)N * nsf);
  for (auto& c : sac) c = gen_sf(kd.sft, r);
  for (auto& c : sbc) c = gen_sf(kd.sft, r);
  // reference D = sum_k (a * sfa) (b * sfb), double
  std::vector<double> av(ac.size()), bv(bc.size());
  for (size_t i = 0; i < ac.size(); ++i) av[i] = decode(kd.et, ac[i]);
  for (size_t i = 0; i < bc.size(); ++i) bv[i] = decode(kd.et, bc[i]);
  if (kd.scaled) {
    for (int m = 0; m < Mt; ++m)
      for (int k = 0; k < Ktot; ++k) av[(size_t)m * Ktot + k] *= dec_sf(kd.sft, sac[(size_t)m * nsf + k / kd.vs]);
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < Ktot; ++k) bv[(size_t)n * Ktot + k] *= dec_sf(kd.sft, sbc[(size_t)n * nsf + k / kd.vs]);
  }
  B.ref.assign((size_t)Mt * N, 0.0);
  for (int m = 0; m < Mt; ++m)
    for (int n = 0; n < N; ++n) {
      double s = 0;
      const double* x = &av[(size_t)m * Ktot];
      const double* y = &bv[(size_t)n * Ktot];
      for (int k = 0; k < Ktot; ++k) s += x[k] * y[k];
      B.ref[(size_t)m * N + n] = s;
    }
  // shared-memory images: logical K-major rows split into 128 B buffers, 128B-swizzled, per CTA
  auto swz = [&](std::vector<uint8_t>& img, size_t base, int rows, int rr, const std::vector<uint8_t>& lrow) {
    for (int x = 0; x < kbtot; ++x) {
      int buf = x / 128;
      uint32_t lin = rr * 128 + x % 128;
      uint32_t phys = lin ^ (((lin >> 7) & 7) << 4);
      img[base + (size_t)buf * rows * 128 + phys] = lrow[x];
    }
  };
  const int a_bytes = 128 * kbtot, b_bytes = Nc * kbtot;
  B.a_img.assign((size_t)a_bytes * B.ncta, 0);
  B.b_img.assign((size_t)b_bytes * B.ncta, 0);
  std::vector<uint8_t> lrow(kbtot);
  for (int m = 0; m < Mt; ++m) {
    std::fill(lrow.begin(), lrow.end(), 0);
    for (int k = 0; k < Ktot; ++k) smem_put(lrow.data(), k, ac[(size_t)m * Ktot + k], kd.et);
    swz(B.a_img, (size_t)(m / 128) * a_bytes, 128, m % 128, lrow);
  }
  for (int n = 0; n < N; ++n) {
    std::fill(lrow.begin(), lrow.end(), 0);
    for (int k = 0; k < Ktot; ++k) smem_put(lrow.data(), k, bc[(size_t)n * Ktot + k], kd.et);
    swz(B.b_img, (size_t)(n / Nc) * b_bytes, Nc, n % Nc, lrow);
  }
  // tensor-memory A image: lane = row, kb bytes (kb / 4 columns) per MMA step
  const int a_cols = kSteps * kd.kb / 4;
  B.at_img.assign((size_t)B.ncta * 128 * a_cols, 0);
  for (int m = 0; m < Mt; ++m) {
    std::vector<uint8_t> bytes((size_t)a_cols * 4, 0);
    for (int k = 0; k < Ktot; ++k)
      tmem_put(&bytes[(size_t)(k / kd.K) * kd.kb], k % kd.K, ac[(size_t)m * Ktot + k], kd.et);
    memcpy(&B.at_img[(size_t)m * a_cols], bytes.data(), bytes.size());
  }
  // scale factors: SF index s of a row -> group g = s / 4, byte s % 4. Tensor memory (32-lane layout, copied to
  // all four lane quarters): SFA row m at lane m % 32, column COL_SFA + 4g + m / 32; SFB column n at lane n % 32,
  // column COL_SFB + 4Hg + n / 32 with H = 1 (N <= 128) or 2 (N > 128). smem chunks for tcgen05.cp (32 rows x 16 B):
  // SFA chunk g, then SFB chunks (g, h), byte = row32 * 16 + col * 4 + (s % 4).
  B.H = N > 128 ? 2 : 1;
  B.G = nsf / 4;
  B.sfa_img.assign((size_t)B.ncta * 128 * SFA_COLS, 0);
  B.sfb_img.assign((size_t)B.ncta * 128 * SFB_COLS, 0);
  const int nchunk = B.G + B.G * B.H;
  B.sf_img.assign((size_t)B.ncta * nchunk * 512, 0);
  if (kd.scaled) {
    for (int cta = 0; cta < B.ncta; ++cta) {
      uint32_t* ta = &B.sfa_img[(size_t)cta * 128 * SFA_COLS];
      uint32_t* tb = &B.sfb_img[(size_t)cta * 128 * SFB_COLS];
      uint8_t* sc = &B.sf_img[(size_t)cta * nchunk * 512];
      for (int mm = 0; mm < 128; ++mm)
        for (int s = 0; s < nsf; ++s) {
          uint32_t v = sac[(size_t)(cta * 128 + mm) * nsf + s];
          int g = s / 4, by = s % 4, col = 4 * g + mm / 32;
          for (int q = 0; q < 4; ++q) ta[(size_t)(mm % 32 + 32 * q) * SFA_COLS + col] |= v << (8 * by);
          sc[(size_t)g * 512 + (mm % 32) * 16 + (mm / 32) * 4 + by] = (uint8_t)v;
        }
      for (int n = 0; n < N; ++n)
        for (int s = 0; s < nsf; ++s) {
          uint32_t v = sbc[(size_t)n * nsf + s];
          int g = s / 4, by = s % 4, col = 4 * B.H * g + n / 32;
          for (int q = 0; q < 4; ++q) tb[(size_t)(n % 32 + 32 * q) * SFB_COLS + col] |= v << (8 * by);
          int h = (n / 32) / 4, c4 = (n / 32) % 4;
          sc[(size_t)(B.G + g * B.H + h) * 512 + (n % 32) * 16 + c4 * 4 + by] = (uint8_t)v;
        }
    }
  }
  // per-step descriptors
  Params& p = B.p;
  memset(&p, 0, sizeof(p));
  p.a_bytes = a_bytes;
  p.b_bytes = b_bytes;
  p.sf_bytes = kd.scaled ? nchunk * 512 : 0;
  p.a_cols = a_cols;
  p.scaled = kd.scaled;
  p.N = N;
  p.n_cpa = kd.scaled ? B.G : 0;
  p.n_cpb = kd.scaled ? B.G * B.H : 0;
  p.lbo_abs = kd.k96;
  for (int j = 0; j < kSteps; ++j) {
    int x0 = kd.kb * j, buf = x0 / 128, off = x0 % 128, last = (x0 + kd.kb - 1) / 128;
    p.a_off[j] = buf * 128 * 128 + off;
    p.a_nxt[j] = last * 128 * 128;
    p.b_off[j] = buf * Nc * 128 + off;
    p.b_nxt[j] = last * Nc * 128;
    p.at_col[j] = j * kd.kb / 4;
    int sj = kd.scaled ? j * kd.K / kd.vs : 0, g = sj / 4, id = sj % 4;
    p.sfa_tm[j] = (COL_SFA + 4 * g) | ((uint32_t)id << 30);
    p.sfb_tm[j] = (COL_SFB + 4 * B.H * g) | ((uint32_t)id << 30);
    p.idesc[j] = make_idesc(kd, Mt, N, id);
  }
  return B;
}

// ------------------------------------------------------------------------------------------------ host: launch
using KFn = void (*)(Params);
template <int PK>
static KFn pick_mma_t(bool at, bool cg2) {
  if (at) return cg2 ? k_mma<PK, true, true> : k_mma<PK, true, false>;
  return cg2 ? k_mma<PK, false, true> : k_mma<PK, false, false>;
}
static KFn pick_mma(int pk, bool at, bool cg2) {
  switch (pk) {
    case PK_F16: return pick_mma_t<PK_F16>(at, cg2);
    case PK_TF32: return pick_mma_t<PK_TF32>(at, cg2);
    case PK_F8F6F4: return pick_mma_t<PK_F8F6F4>(at, cg2);
    case PK_MXF8F6F4: return pick_mma_t<PK_MXF8F6F4>(at, cg2);
    case PK_MXF4: return pick_mma_t<PK_MXF4>(at, cg2);
    case PK_NVF4_B16: return pick_mma_t<PK_NVF4_B16>(at, cg2);
    default: return pick_mma_t<PK_NVF4_B32>(at, cg2);
  }
}
using PFn = void (*)(Params, ulonglong2*, int*, unsigned long long*, uint64_t, uint64_t);
static PFn pick_peak(int pk, bool cg2) {
#define PP(K) return cg2 ? k_peak<K, true> : k_peak<K, false>
  switch (pk) {
    case PK_F16: PP(PK_F16);
    case PK_TF32: PP(PK_TF32);
    case PK_F8F6F4: PP(PK_F8F6F4);
    case PK_MXF8F6F4: PP(PK_MXF8F6F4);
    case PK_MXF4: PP(PK_MXF4);
    case PK_NVF4_B16: PP(PK_NVF4_B16);
    default: PP(PK_NVF4_B32);
  }
#undef PP
}

struct DevBuild {
  Params p;
  std::vector<void*> ptrs;
  template <class T>
  T* up(const std::vector<T>& v) {
    void* d = nullptr;
    size_t bytes = std::max<size_t>(v.size() * sizeof(T), 16);
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemset(d, 0, bytes));
    if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    ptrs.push_back(d);
    return (T*)d;
  }
  explicit DevBuild(const Build& B) {
    p = B.p;
    p.a_img = up(B.a_img);
    p.b_img = up(B.b_img);
    p.sf_img = up(B.sf_img);
    p.at_img = up(B.at_img);
    p.sfa_img = up(B.sfa_img);
    p.sfb_img = up(B.sfb_img);
    p.d_out = up(std::vector<float>((size_t)B.Mt * B.N));
    p.t_out = up(std::vector<long long>(kOut));
  }
  ~DevBuild() {
    for (void* d : ptrs) cudaFree(d);
  }
};
static int smem_bytes(const Params& p) { return 1024 + p.a_bytes + p.b_bytes + p.sf_bytes; }

static void launch_mma(KFn kern, const Params& p, bool cg2) {
  CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(p)));
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(cg2 ? 2 : 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem_bytes(p);
  if (cg2) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  CK(cudaLaunchKernelEx(&cfg, kern, p));
  CK(cudaDeviceSynchronize());
}

static const char* kAsrc[2] = {"smem", "tmem"};

static bool check(const KindDef& kd, const Build& B, DevBuild& D, KFn kern, bool at, bool cg2, int use_cp) {
  Params p = D.p;
  p.mode = 0;
  p.use_cp = use_cp;
  CK(cudaMemset(p.d_out, 0xFF, (size_t)B.Mt * B.N * 4));  // NaN fill
  launch_mma(kern, p, cg2);
  std::vector<float> h((size_t)B.Mt * B.N);
  CK(cudaMemcpy(h.data(), p.d_out, h.size() * 4, cudaMemcpyDeviceToHost));
  double maxref = 0, maxerr = 0;
  for (size_t i = 0; i < h.size(); ++i) maxref = std::max(maxref, std::fabs(B.ref[i]));
  long bad = 0;
  for (size_t i = 0; i < h.size(); ++i) {
    double e = std::fabs((double)h[i] - B.ref[i]);
    if (!(e == e)) e = INFINITY;
    maxerr = std::max(maxerr, e);
    if (e > 1e-3 * maxref) ++bad;
  }
  const double rel = maxerr / maxref;
  printf("C kind=%s cg=%d a=%s N=%d sf=%s maxerr=%.3e maxref=%.3e rel=%.2e bad=%ld %s\n", kd.name, cg2 ? 2 : 1,
         kAsrc[at], B.N, kd.scaled ? (use_cp ? "cp" : "st") : "-", maxerr, maxref, rel, bad,
         (rel < 1e-3 && bad == 0) ? "PASS" : "FAIL");
  fflush(stdout);
  return rel < 1e-3 && bad == 0;
}

static void timing(const KindDef& kd, const Build& B, DevBuild& D, KFn kern, bool at, bool cg2, int mode) {
  Params p = D.p;
  p.mode = mode;
  CK(cudaMemset(p.t_out, 0, kOut * 8));
  launch_mma(kern, p, cg2);
  std::vector<long long> h(kOut);
  CK(cudaMemcpy(h.data(), p.t_out, kOut * 8, cudaMemcpyDeviceToHost));
  auto col = [&](int c) { return std::vector<double>(h.begin() + c * kReps, h.begin() + (c + 1) * kReps); };
  Stat lat = stat_of(col(0)), com = stat_of(col(1)), iss = stat_of(col(2));
  const int ncp = (B.p.n_cpa + B.p.n_cpb) * (kQ2 - kQ1) / kSteps;  // copies between the two queue depths
  std::vector<double> slope;
  for (int r = 0; r < kReps; ++r)
    slope.push_back((double)(h[4 * kReps + r] - h[3 * kReps + r]) / (mode == 3 ? ncp : (kQ2 - kQ1)));
  Stat sl = stat_of(slope);
  const double ab = at ? 0.0 : 128.0 * kd.kb;
  const double bb = (double)B.Nc * kd.kb;
  const double sfb = (mode == 2 || mode == 4) ? (B.p.n_cpa + B.p.n_cpb) * 512.0 / kSteps : 0.0;
  const char* mname = mode == 1 ? "mma" : mode == 2 ? "mma+sfcp" : mode == 3 ? "cp" : "mma+sfcp_dummy";
  printf("T kind=%s cg=%d a=%s N=%d mode=%s lat=%.0f commit=%.0f issue4=%.0f cyc=%.2f [%.2f-%.2f] smemB=%.0f macs=%.0f "
         "cps_per_stage=%d\n",
         kd.name, cg2 ? 2 : 1, kAsrc[at], B.N, mname, lat.med, com.med, iss.med, sl.med, sl.lo, sl.hi,
         mode == 3 ? 512.0 : ab + bb + sfb, 128.0 * B.N * kd.K, B.p.n_cpa + B.p.n_cpb);
  fflush(stdout);
}

static int find_kind(const char* name) {
  for (int i = 0; i < kNumKinds; ++i)
    if (!strcmp(kKinds[i].name, name)) return i;
  return -1;
}

static std::string wall() {
  auto now = std::chrono::system_clock::now();
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  int ms = (int)(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
  char buf[64];
  std::tm tm;
  gmtime_r(&t, &tm);
  strftime(buf, sizeof(buf), "%Y/%m/%d %H:%M:%S", &tm);
  char out[80];
  snprintf(out, sizeof(out), "%s.%03d", buf, ms);
  return out;
}

static void peak(const KindDef& kd, bool cg2, int ms_run) {
  const int N = 256;
  Build B = build(kd, N, cg2, 12345);
  DevBuild D(B);
  Params p = D.p;
  PFn kern = pick_peak(kd.pk, cg2);
  int sms;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int smem = std::max(smem_bytes(p), 160 * 1024);  // one CTA per SM
  CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  int grid = sms;
  if (cg2) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cfg.gridDim = dim3(sms);
    int ncl = 0;
    CK(cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg));
    grid = std::min(sms, 2 * ncl);
  }
  cfg.gridDim = dim3(grid);
  ulonglong2* d_s;
  int* d_n;
  unsigned long long* d_m;
  CK(cudaMalloc(&d_s, (size_t)grid * kMaxSamp * sizeof(ulonglong2)));
  CK(cudaMalloc(&d_n, grid * 4));
  CK(cudaMalloc(&d_m, grid * 8));
  CK(cudaMemset(d_n, 0, grid * 4));
  CK(cudaMemset(d_m, 0, grid * 8));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  const uint64_t run_ns = (uint64_t)ms_run * 1000000ull, samp_ns = 10000000ull;
  std::string w0 = wall();
  CK(cudaEventRecord(e0));
  CK(cudaLaunchKernelEx(&cfg, kern, p, d_s, d_n, d_m, run_ns, samp_ns));
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  CK(cudaGetLastError());
  std::string w1 = wall();
  float ms;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  std::vector<ulonglong2> hs((size_t)grid * kMaxSamp);
  std::vector<int> hn(grid);
  std::vector<unsigned long long> hm(grid);
  CK(cudaMemcpy(hs.data(), d_s, hs.size() * sizeof(ulonglong2), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hn.data(), d_n, grid * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hm.data(), d_m, grid * 8, cudaMemcpyDeviceToHost));
  unsigned long long tot = 0;
  for (int i = 0; i < grid; ++i) tot += hm[i];
  const double macs = (double)(cg2 ? 256 : 128) * N * kd.K;  // per MMA instruction
  const double flops = (double)tot * 2.0 * macs;
  // in-kernel window: first to last sample of the issuing CTAs
  uint64_t T0 = ~0ull, T1 = 0;
  std::vector<double> cyc_per_mma, mhz_all;
  for (int c = 0; c < grid; ++c) {
    if (hn[c] < 2) continue;
    const ulonglong2* s = &hs[(size_t)c * kMaxSamp];
    T0 = std::min<uint64_t>(T0, s[0].x);
    T1 = std::max<uint64_t>(T1, s[hn[c] - 1].x);
    if (hm[c]) cyc_per_mma.push_back((double)(s[hn[c] - 1].y - s[0].y) / hm[c]);
    mhz_all.push_back((double)(s[hn[c] - 1].y - s[0].y) * 1e3 / (double)(s[hn[c] - 1].x - s[0].x));
  }
  Stat cs = stat_of(cyc_per_mma), mz = stat_of(mhz_all);
  printf("P kind=%s cg=%d N=%d ctas=%d sms_issuing=%d ms_event=%.1f ms_inkernel=%.1f tflops_event=%.1f "
         "tflops_inkernel=%.1f clock_mhz_run=%.1f [%.1f-%.1f] cyc_per_mma=%.2f [%.2f-%.2f] macs_per_mma_per_sm=%.0f "
         "wall_start=%s wall_end=%s\n",
         kd.name, cg2 ? 2 : 1, N, grid, cg2 ? grid / 2 : grid, ms, (T1 - T0) * 1e-6, flops / (ms * 1e-3) / 1e12,
         flops / ((T1 - T0) * 1e-9) / 1e12, mz.med, mz.lo, mz.hi, cs.med, cs.lo, cs.hi, 128.0 * N * kd.K, w0.c_str(),
         w1.c_str());
  printf("P   clock vs time, 100 ms windows (MHz over CTAs: median / min / max):");
  for (int w = 0;; ++w) {
    uint64_t wa = T0 + (uint64_t)w * 100000000ull, wb = wa + 100000000ull;
    std::vector<double> v;
    for (int c = 0; c < grid; ++c) {
      const ulonglong2* s = &hs[(size_t)c * kMaxSamp];
      int ia = -1, ib = -1;
      for (int k = 0; k < hn[c]; ++k) {
        if (ia < 0 && s[k].x >= wa) ia = k;
        if (s[k].x <= wb) ib = k;
      }
      if (ia >= 0 && ib > ia) v.push_back((double)(s[ib].y - s[ia].y) * 1e3 / (double)(s[ib].x - s[ia].x));
    }
    if (v.empty() || wa >= T1) break;
    Stat st = stat_of(v);
    printf(" | %d-%dms %.0f/%.0f/%.0f", w * 100, w * 100 + 100, st.med, st.lo, st.hi);
  }
  printf("\n");
  fflush(stdout);
  cudaFree(d_s);
  cudaFree(d_n);
  cudaFree(d_m);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
}

// 1 when this image was built arch-specific for sm_103a (K = 96 descriptors need it), else 0.
__global__ void k_arch_specific(int* out) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1030
  *out = 1;
#else
  *out = 0;
#endif
}

int main(int argc, char** argv) {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  const std::string cmd = argc > 1 ? argv[1] : "list";
  if (cmd == "list") {
    for (int i = 0; i < kNumKinds; ++i)
      printf("%-18s %-50s K=%d bytes/row/MMA=%d\n", kKinds[i].name, kKinds[i].ptx, kKinds[i].K, kKinds[i].kb);
    return 0;
  }
  print_env("mma_cost_lowbit");
  printf("clock %.0f MHz\n", measure_mhz());
  int cc_major = 0, cc_minor = 0;
  CK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0));
  CK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0));
  int* d_spec;
  int spec = 0;
  CK(cudaMalloc(&d_spec, sizeof(int)));
  k_arch_specific<<<1, 1>>>(d_spec);
  CK(cudaMemcpy(&spec, d_spec, sizeof(int), cudaMemcpyDeviceToHost));
  const bool has_k96 = cc_major == 10 && cc_minor == 3 && spec;  // K = 96: an sm_103a image on an sm_103 GPU
  int failed = 0;
  if (cmd == "sweep" && argc >= 4) {
    const int ki = find_kind(argv[2]);
    if (ki < 0) { printf("unknown kind %s\n", argv[2]); return 2; }
    const KindDef& kd = kKinds[ki];
    if (kd.k96 && !has_k96) {
      printf("skip %s: K = 96 needs an sm_103a build on an sm_103 GPU\n", kd.name);
      return 0;
    }
    const bool at = !strcmp(argv[3], "tmem");
    printf("# kind %s: %s, K=%d, %d B per row per MMA, A from %s\n", kd.name, kd.ptx, kd.K, kd.kb, kAsrc[at]);
    for (int cg = 1; cg <= 2; ++cg)
      for (int N : {32, 64, 128, 256}) {
        const bool cg2 = cg == 2;
        Build B = build(kd, N, cg2, 1000 + 17 * ki + N + 7 * cg);
        DevBuild D(B);
        KFn kern = pick_mma(kd.pk, at, cg2);
        printf("# cg=%d N=%d idesc[0..2]=0x%08x 0x%08x 0x%08x smem A %d B %d SF %d B, SF cps per stage %d+%d\n", cg, N,
               B.p.idesc[0], B.p.idesc[1], B.p.idesc[2], B.p.a_bytes, B.p.b_bytes, B.p.sf_bytes, B.p.n_cpa, B.p.n_cpb);
        const bool ok_st = check(kd, B, D, kern, at, cg2, 0);
        const bool ok_cp = !kd.scaled || check(kd, B, D, kern, at, cg2, 1);
        if (!ok_st || !ok_cp) {  // a wrong instruction is not timed
          ++failed;
          continue;
        }
        timing(kd, B, D, kern, at, cg2, 1);
        if (kd.scaled) {
          timing(kd, B, D, kern, at, cg2, 2);
          timing(kd, B, D, kern, at, cg2, 3);
          if (!at) timing(kd, B, D, kern, at, cg2, 4);
        }
      }
  } else if (cmd == "peak" && argc >= 3) {
    const int ms_run = argc > 3 ? atoi(argv[3]) : 1000;
    if (ms_run <= 0 || ms_run >= 10 * (kMaxSamp - 1)) {  // one sample per 10 ms per CTA
      printf("run length must be 1 to %d ms\n", 10 * (kMaxSamp - 1) - 1);
      return 2;
    }
    for (int i = 0; i < kNumKinds; ++i) {
      if (strcmp(argv[2], "all") && strcmp(argv[2], kKinds[i].name)) continue;
      if (kKinds[i].k96 && !has_k96) {
        printf("skip %s: K = 96 needs an sm_103a build on an sm_103 GPU\n", kKinds[i].name);
        continue;
      }
      for (int cg = 1; cg <= 2; ++cg) peak(kKinds[i], cg == 2, ms_run);
    }
  } else {
    printf("usage: %s list | sweep <kind> smem|tmem | peak <kind>|all [ms]\n", argv[0]);
    return 2;
  }
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  if (failed) printf("%d configurations failed their check and were not timed\n", failed);
  return failed ? 1 : 0;
}
