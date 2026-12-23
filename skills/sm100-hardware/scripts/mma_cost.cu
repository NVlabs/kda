// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// mma_cost.cu: cost of tcgen05.mma kind::f16 (BF16 in, F32 accumulate), K = 16 per instruction.
// For each N, A from shared memory vs A from tensor memory (B always from shared memory), cta_group::1 (M = 128)
// vs cta_group::2 (M = 256 over a 2-CTA cluster, each CTA holding 128 rows of A and N/2 rows of B). One CTA (or
// one cluster) on the GPU; all values in SM cycles (clock64 of the issuing warp).
//   lat    : clock64; one MMA; tcgen05.commit -> mbarrier; try_wait loop; clock64   (queue empty before)
//   commit : same without the MMA (floor of the commit/mbarrier round trip)
//   issue  : clock64 around issuing 4 MMAs into an empty queue (no wait)
//   cyc/MMA: slope of (Q MMAs + commit + wait) between Q = 64 and Q = 320, accumulating into one D
//            (dalt: alternate two D tiles; same-D dependence check)
// Issue: warp 0 runs converged and elect.sync picks the issuing lane (tid0: an `if (threadIdx.x == 0)` region).
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o mma_cost mma_cost.cu
// Run:   ./mma_cost  (plain), or  ./lock.sh base ./mma_cost  /  ./lock.sh boost ./mma_cost  (fixed SM clock)
// Recorded GB300 output: recorded/mma_cost.out.
#include "micro.cuh"

constexpr int kReps = 9;
constexpr int kQ1 = 64, kQ2 = 320;
// out[cfg]: lat[kReps], commit[kReps], issue[kReps], tq1[kReps], tq2[kReps]
constexpr int kOut = 5 * kReps;

template <bool A_TMEM, bool CG2, bool ELECT>
__global__ void __launch_bounds__(128, 1) k_mma(long long* out, int N, int dalt) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bar;
  __shared__ uint32_t tsh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t rank = CG2 ? cluster_ctarank() : 0;
  uint16_t* h = (uint16_t*)sm;  // A 16 KB | B 32 KB, random bf16 in +-[0.5, 2)
  for (int i = threadIdx.x; i < 24576; i += blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u ^ (rank * 40503u + 17u);
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    h[i] = (uint16_t)((x & 0x8000) | ((126 + ((x >> 7) & 1)) << 7) | (x & 0x7F));
  }
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
  }
  if (warp == 0) {
    if (CG2) {
      tmem_alloc_2cta(&tsh, 512);
      tmem_relinquish_2cta();
    } else {
      tmem_alloc(&tsh, 512);
      tmem_relinquish();
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  if (A_TMEM) {  // A (128 rows x 4 k-steps x 16 bf16) in TMEM columns 256..287: warp q owns lanes 32q..32q+31
    uint32_t r[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 8; ++c) r[c] = (uint32_t)h[(lane * 8 + c + j * 64) & 8191] * 0x10001u;
      tmem_st8(tbase + ((uint32_t)(32 * warp) << 16) + 256 + 8 * j, r);
    }
    tmem_st_wait();
  }
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();

  const bool runner = ELECT ? (warp == 0) : (threadIdx.x == 0);
  if (runner && rank == 0) {
    const uint32_t sa = smem_u32(sm), sb = sa + 16384;
    uint64_t ad[4], bd[4];
    uint32_t at[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ad[k] = make_sdesc_sw128(sa + 32 * k);
      bd[k] = make_sdesc_sw128(sb + 32 * k);
      at[k] = tbase + 256 + 8 * k;
    }
    const uint32_t idesc = make_idesc_bf16(CG2 ? 256 : 128, N);
    const uint32_t d0 = tbase, d1 = dalt ? tbase + 128 : tbase;
    uint32_t ph = 0;
#define ISSUE_ONE(k, d)                                                     \
  do {                                                                      \
    if (A_TMEM) {                                                           \
      if (CG2) mma_ts_2cta(d, at[k], bd[k], idesc, 1);                      \
      else mma_ts(d, at[k], bd[k], idesc, 1);                               \
    } else {                                                                \
      if (CG2) mma_ss_2cta(d, ad[k], bd[k], idesc, 1);                      \
      else mma_ss(d, ad[k], bd[k], idesc, 1);                               \
    }                                                                       \
  } while (0)
#define ELECTED (ELECT ? elect_one() : true)
#define SYNCW() \
  if (ELECT) __syncwarp()
#define COMMIT()                    \
  if (ELECTED) {                    \
    if (CG2) mma_commit_2cta(&bar, 1); \
    else mma_commit(&bar);          \
  }                                 \
  SYNCW()
    auto wait = [&]() {
      mbar_wait(&bar, ph);
      ph ^= 1;
    };
    auto issue_q = [&](int q) {
#pragma unroll 1
      for (int i = 0; i < q; i += 4) {
        if (ELECTED) {
          ISSUE_ONE(0, d0);
          ISSUE_ONE(1, d1);
          ISSUE_ONE(2, d0);
          ISSUE_ONE(3, d1);
        }
        SYNCW();
      }
    };
    long long* o = out;
    // warm-up
    issue_q(64);
    COMMIT();
    wait();
#pragma unroll 1
    for (int r = 0; r < kReps; ++r) {  // latency of one MMA
      long long t0 = clock64();
      if (ELECTED) ISSUE_ONE(0, d0);
      SYNCW();
      COMMIT();
      wait();
      long long t1 = clock64();
      o[r] = t1 - t0;
    }
#pragma unroll 1
    for (int r = 0; r < kReps; ++r) {  // commit round trip with nothing queued
      long long t0 = clock64();
      COMMIT();
      wait();
      long long t1 = clock64();
      o[kReps + r] = t1 - t0;
    }
#pragma unroll 1
    for (int r = 0; r < kReps; ++r) {  // issue cost of 4 MMAs into an empty queue
      long long t0 = clock64(), t1 = t0;
      if (ELECTED) {
        ISSUE_ONE(0, d0);
        ISSUE_ONE(1, d1);
        ISSUE_ONE(2, d0);
        ISSUE_ONE(3, d1);
        t1 = clock64();
      }
      SYNCW();
      COMMIT();
      wait();
      if (ELECT) t1 = __shfl_sync(0xffffffffu, t1, 0);
      o[2 * kReps + r] = t1 - t0;
    }
#pragma unroll 1
    for (int r = 0; r < kReps; ++r) {  // deep queue: Q1 and Q2
      long long t0 = clock64();
      issue_q(kQ1);
      COMMIT();
      wait();
      long long t1 = clock64();
      issue_q(kQ2);
      COMMIT();
      wait();
      long long t2 = clock64();
      o[3 * kReps + r] = t1 - t0;
      o[4 * kReps + r] = t2 - t1;
    }
  }
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();
  if (warp == 0) {
    if (CG2) tmem_dealloc_2cta(tbase, 512);
    else tmem_dealloc(tbase, 512);
  }
}

template <bool A_TMEM, bool CG2, bool ELECT>
void run(const char* tag, int N, int dalt) {
  auto kern = k_mma<A_TMEM, CG2, ELECT>;
  const int smem = 49 * 1024 + 1024;
  CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  long long* d;
  CK(cudaMalloc(&d, kOut * 8));
  CK(cudaMemset(d, 0, kOut * 8));
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(CG2 ? 2 : 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  if (CG2) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  CK(cudaLaunchKernelEx(&cfg, kern, d, N, dalt));
  CK(cudaDeviceSynchronize());
  std::vector<long long> h(kOut);
  CK(cudaMemcpy(h.data(), d, kOut * 8, cudaMemcpyDeviceToHost));
  CK(cudaFree(d));
  auto col = [&](int c) { return std::vector<double>(h.begin() + c * kReps, h.begin() + (c + 1) * kReps); };
  Stat lat = stat_of(col(0)), com = stat_of(col(1)), iss = stat_of(col(2));
  std::vector<double> slope;
  for (int r = 0; r < kReps; ++r) slope.push_back((double)(h[4 * kReps + r] - h[3 * kReps + r]) / (kQ2 - kQ1));
  Stat sl = stat_of(slope);
  const int M = CG2 ? 256 : 128;
  // math floor at 4096 BF16 MAC / clk / SM (8192 flops): per SM, 128 x N x 16 MACs
  const double floor_clk = 128.0 * N * 16 / 4096.0;
  const double smem_bytes = (A_TMEM ? 0 : 128 * 32) + (CG2 ? N / 2 : N) * 32;  // per SM per MMA
  printf("%-26s M=%3d N=%3d dalt=%d | lat %6.0f [%5.0f-%5.0f] | commit %5.0f [%4.0f-%4.0f] | issue4 %4.0f [%3.0f-%3.0f] "
         "| cyc/MMA %7.2f [%6.2f-%6.2f] | math floor %5.1f | smem B/MMA/SM %5.0f -> %5.1f B/clk\n",
         tag, M, N, dalt, lat.med, lat.lo, lat.hi, com.med, com.lo, com.hi, iss.med, iss.lo, iss.hi, sl.med, sl.lo, sl.hi,
         floor_clk, smem_bytes, smem_bytes / sl.med);
}

int main() {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("mma_cost");
  printf("clock %.0f MHz\n", measure_mhz());
  for (int N : {32, 64, 128, 256}) {
    run<false, false, true>("A smem  cg1 elect", N, 0);
    run<true, false, true>("A tmem  cg1 elect", N, 0);
    run<false, true, true>("A smem  cg2 elect", N, 0);
    run<true, true, true>("A tmem  cg2 elect", N, 0);
    run<false, false, false>("A smem  cg1 tid0", N, 0);
    run<true, false, false>("A tmem  cg1 tid0", N, 0);
    if (N <= 128) {
      run<false, false, true>("A smem  cg1 elect", N, 1);
      run<true, false, true>("A tmem  cg1 elect", N, 1);
    }
  }
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
