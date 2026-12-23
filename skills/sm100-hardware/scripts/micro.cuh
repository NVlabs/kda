// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// micro.cuh: shared helpers for clock_check, launch_cost, mma_cost, mma_cost_lowbit, overlap, overlap2, handoff,
// tma_sweep and layout_probe.
// The tcgen05 / mbarrier / bulk-copy / named-barrier wrappers are inline PTX so that each measured instruction is
// exactly the one named. In a kernel prefer the CUDA C++ forms: cuda::ptx::tcgen05_mma, tcgen05_commit,
// tcgen05_alloc, tcgen05_ld_32x32b, mbarrier_init, mbarrier_try_wait_parity, cp_async_bulk, fence_proxy_async;
// cg::invoke_one on a 32-thread tile for elect.sync; __barrier_sync_count for bar.sync (bar.arrive has no CUDA C++
// form). Everything else is plain CUDA C++.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)
#define DEVI __device__ __forceinline__

// First kernel of every program, a cheap one for ncu to profile when the clock is held with
//   ncu --clock-control base|boost --cache-control none --launch-count 1 --metrics gpc__cycles_elapsed.max ./bin
// (one pass on the first kernel, then the SM clock stays fixed for the rest of the process; see lock.sh).
__global__ void clocklock_trigger() {}

DEVI uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI uint32_t smid() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}

// elect.sync: one lane of a converged warp (lane 0 when all are active). Keeps tcgen05 issue in straight-line code;
// an `if (threadIdx.x == 0)` region makes ptxas wrap every tcgen05.mma in its own ELECT loop.
DEVI bool elect_one() {
  uint32_t p;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.b32 %0, 1, 0, P;\n}" : "=r"(p));
  return p != 0;
}

// ---------------- mbarrier ----------------
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// Wait for an mbarrier phase: try_wait.parity (suspend-time hint 10,000,000 ns) looped inside the PTX.
// CUDA C++: while (!cuda::ptx::mbarrier_try_wait_parity(bar, parity)) {}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000; @!p bra W_%=; }"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// ---------------- named barriers (bar.sync = __barrier_sync_count in CUDA C++; bar.arrive has no CUDA C++ form) ----
DEVI void named_bar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void named_bar_arrive(uint32_t id, uint32_t n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// ---------------- 1-D bulk copy (TMA engine, no tensor map) ----------------
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

// ---------------- tcgen05 / TMEM ----------------
DEVI void tmem_alloc(uint32_t* dst_smem, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(dst_smem)), "r"(ncols)
               : "memory");
}
DEVI void tmem_relinquish() { asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory"); }
DEVI void tmem_dealloc(uint32_t taddr, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(ncols) : "memory");
}
DEVI void tmem_alloc_2cta(uint32_t* dst_smem, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(dst_smem)), "r"(ncols)
               : "memory");
}
DEVI void tmem_relinquish_2cta() { asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory"); }
DEVI void tmem_dealloc_2cta(uint32_t taddr, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(ncols) : "memory");
}
DEVI void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
DEVI void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// D[tmem] (+)= A[smem desc] * B[smem desc]^T, bf16 in, f32 accumulate.
DEVI void mma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// Same with A in tensor memory.
DEVI void mma_ts(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
DEVI void mma_ss_2cta(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
DEVI void mma_ts_2cta(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// Arrive once on an mbarrier when all prior tcgen05.mma of this thread complete.
DEVI void mma_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar))
               : "memory");
}
DEVI void mma_commit_2cta(uint64_t* bar, uint16_t mask) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(
          smem_u32(bar)),
      "h"(mask)
      : "memory");
}
// Instruction descriptor for kind::f16: D = F32, A = B = BF16, both K-major; N / 8 at bit 17, M / 16 at bit 24.
__host__ __device__ constexpr uint32_t make_idesc_bf16(int M, int N) {
  return 0x490u | (uint32_t(N >> 3) << 17) | (uint32_t(M >> 4) << 24);  // 0x490 = F32 D, BF16 A, BF16 B
}
// Shared-memory descriptor, K-major, 128B swizzle (rows of 128 B, 8-row atoms of 1024 B): start address / 16,
// leading offset 16 B, stride offset 1024 B, version bit 46, swizzle mode 2 at bit 61.
DEVI uint64_t make_sdesc_sw128(uint32_t saddr) {
  constexpr uint64_t kFixed = (1ull << 16) | (uint64_t(1024 / 16) << 32) | (1ull << 46) | (2ull << 61);
  return kFixed | uint64_t((saddr >> 4) & 0x3FFFu);
}
// tcgen05.ld 32x32b.x32: this warp's 32 TMEM lanes, 32 consecutive columns, one 32-bit value per column.
#define TMEM_R4(i) "=r"(r[i]), "=r"(r[i + 1]), "=r"(r[i + 2]), "=r"(r[i + 3])
DEVI void tmem_ld32(uint32_t taddr, uint32_t (&r)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, "
               "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
               : TMEM_R4(0), TMEM_R4(4), TMEM_R4(8), TMEM_R4(12), TMEM_R4(16), TMEM_R4(20), TMEM_R4(24), TMEM_R4(28)
               : "r"(taddr)
               : "memory");
}
#undef TMEM_R4
DEVI void tmem_ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
DEVI void tmem_st8(uint32_t taddr, const uint32_t (&r)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(taddr), "r"(r[0]),
               "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
               : "memory");
}
DEVI void tmem_st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// ---------------- cluster ----------------
DEVI uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// ---------------- host helpers ----------------
struct Stat {
  double med, lo, hi;
};
static inline Stat stat_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v.front(), v.back()};
}
static inline void print_env(const char* name) {
  int drv = 0, rt = 0, dev = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  cudaDeviceProp p;
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&p, dev);
  printf("# %s | %s sm_%d%d, %d SMs | driver API %d, runtime %d\n", name, p.name, p.major, p.minor,
         p.multiProcessorCount, drv, rt);
}

// SM clock seen by a kernel: cycles / ns of a fixed spin, read by one thread.
__global__ void clk_probe(double* mhz, long long cycles) {
  long long c0 = clock64();
  uint64_t t0 = gtimer();
  while (clock64() - c0 < cycles) {
  }
  long long c1 = clock64();
  uint64_t t1 = gtimer();
  if (threadIdx.x == 0) *mhz = (double)(c1 - c0) * 1e3 / (double)(t1 - t0);
}
static inline double measure_mhz() {
  double* d;
  double h;
  CK(cudaMalloc(&d, sizeof(double)));
  clk_probe<<<1, 32>>>(d, 4000000);
  CK(cudaMemcpy(&h, d, sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(d));
  return h;
}

// Low-bit additions (mma_cost_lowbit.cu)
// =====================================================================================================

// PTX kind of a tcgen05.mma. The element types, M, N, K (K = 96 for mxf4 / mxf4nvf4 on sm_103a) and the
// scale-factor IDs live in the 32-bit instruction descriptor, which is a runtime register.
enum PtxKind { PK_F16 = 0, PK_TF32, PK_F8F6F4, PK_MXF8F6F4, PK_MXF4, PK_NVF4_B16, PK_NVF4_B32 };

#define TC_MMA_SS_(cg, kind)                                                                              \
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"                                          \
               "tcgen05.mma.cta_group::" #cg "." kind " [%0], %1, %2, %3, p;\n}" ::"r"(d), "l"(a), "l"(b), \
               "r"(idesc), "r"(acc)                                                                       \
               : "memory")
#define TC_MMA_TS_(cg, kind)                                                                                \
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"                                            \
               "tcgen05.mma.cta_group::" #cg "." kind " [%0], [%1], %2, %3, p;\n}" ::"r"(d), "r"(at), "l"(b), \
               "r"(idesc), "r"(acc)                                                                         \
               : "memory")
#define TC_MMA_SSB_(cg, kind)                                                                                  \
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"                                               \
               "tcgen05.mma.cta_group::" #cg "." kind " [%0], %1, %2, %3, [%5], [%6], p;\n}" ::"r"(d), "l"(a), \
               "l"(b), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)                                                \
               : "memory")
#define TC_MMA_TSB_(cg, kind)                                                                                    \
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"                                                 \
               "tcgen05.mma.cta_group::" #cg "." kind " [%0], [%1], %2, %3, [%5], [%6], p;\n}" ::"r"(d), "r"(at), \
               "l"(b), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)                                                  \
               : "memory")
#define TC_MMA_ALL_(kind, BS)                    \
  do {                                           \
    if constexpr (CG2) {                         \
      if constexpr (A_TMEM) TC_MMA_T##BS(2, kind); \
      else TC_MMA_S##BS(2, kind);                \
    } else {                                     \
      if constexpr (A_TMEM) TC_MMA_T##BS(1, kind); \
      else TC_MMA_S##BS(1, kind);                \
    }                                            \
  } while (0)

// One tcgen05.mma of any kind. d / at / sfa / sfb are tensor-memory addresses (sfa / sfb carry the scale-factor
// byte offset in bits 30-31, as CUTLASS does; the same IDs are also in idesc). a is the A smem descriptor (A_TMEM
// = false) and at the A tensor-memory address (A_TMEM = true).
template <int PK, bool A_TMEM, bool CG2>
DEVI void mma_any(uint32_t d, uint64_t a, uint32_t at, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb,
                  uint32_t acc) {
  if constexpr (PK == PK_F16) TC_MMA_ALL_("kind::f16", S_);
  else if constexpr (PK == PK_TF32) TC_MMA_ALL_("kind::tf32", S_);
  else if constexpr (PK == PK_F8F6F4) TC_MMA_ALL_("kind::f8f6f4", S_);
  else if constexpr (PK == PK_MXF8F6F4) TC_MMA_ALL_("kind::mxf8f6f4.block_scale.block32", SB_);
  else if constexpr (PK == PK_MXF4) TC_MMA_ALL_("kind::mxf4.block_scale.block32", SB_);
  else if constexpr (PK == PK_NVF4_B16) TC_MMA_ALL_("kind::mxf4nvf4.block_scale.block16", SB_);
  else if constexpr (PK == PK_NVF4_B32) TC_MMA_ALL_("kind::mxf4nvf4.block_scale.block32", SB_);
}
// (TC_MMA_T##BS with BS = S_ / SB_ expands to TC_MMA_TS_ / TC_MMA_TSB_, and TC_MMA_S##BS to TC_MMA_SS_ / TC_MMA_SSB_.)

// Shared-memory descriptor, K-major, 128B swizzle (8-row atoms of 1024 B, SBO = 1024).
// lbo_abs = 0: LBO unused (field 1). lbo_abs = 1 (sm_103a): bit 52 set and the LBO field holds the absolute
// shared address of the buffer that continues the K extent past this 128-byte row (K = 96 FP4 reads 48 B per row).
DEVI uint64_t make_sdesc_sw128_lbo(uint32_t saddr, uint32_t next_saddr, int lbo_abs) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)(lbo_abs ? ((next_saddr & 0x3FFFF) >> 4) : 1u) << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 46;
  d |= (uint64_t)(lbo_abs ? 1 : 0) << 52;
  d |= (uint64_t)2 << 61;
  return d;
}
// Descriptor of a tcgen05.cp source: no swizzle, K-major, 8-row core matrices of 16 B (SBO = 128 B, LBO unused).
// A 32x128b copy reads 32 rows x 16 B = 512 contiguous bytes, row r at r * 16.
DEVI uint64_t make_sdesc_cp(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)(128 >> 4) << 32;
  d |= (uint64_t)1 << 46;
  return d;
}
// smem (32 rows x 128 bit) -> tensor memory lanes 0-31, broadcast to the four 32-lane groups (warpx4).
DEVI void tmem_cp_32x128_x4(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
DEVI void tmem_cp_32x128_x4_2cta(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
