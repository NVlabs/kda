// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// handoff.cu: producer/consumer handoff between warps of one CTA: named barrier (bar.arrive / bar.sync
// with an ID) vs mbarrier (arrive + try_wait.parity loop). Side A signals then waits for B; side B waits then signals.
// Round trip = two handoffs, timed by side A over R rounds after W warm-up rounds.
//   group 0: one warp per side (warps 4, 5)   group 1: one warpgroup per side (warps 4-7, 8-11)
//   method 0: named barriers 1 (A->B) and 2 (B->A), thread count = both sides
//   method 1: mbarrier, lane 0 of each signalling warp arrives after __syncwarp (count = warps per side)
//   method 2: mbarrier, every signalling thread arrives (count = threads per side)
// bg = 1: warp 0 keeps tcgen05.mma (M=128, N=256) at full rate and warp 1 streams 32 KB bulk copies (TMA engine)
// from a 1 GiB buffer into a 4-slot smem ring, both until side A finishes. The background rates are reported.
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o handoff handoff.cu
// Run:   ./handoff  (plain), or  ./lock.sh base ./handoff  /  ./lock.sh boost ./handoff  (fixed SM clock)
// Recorded GB300 output: recorded/handoff.out.
#include "micro.cuh"

constexpr int kThreads = 384, kW = 64, kR = 2048;
constexpr uint32_t kSlot = 32768;
constexpr int kSlots = 4;

__global__ void __launch_bounds__(kThreads, 1)
    k_handoff(long long* out, int method, int group, int bg, const uint8_t* gsrc, size_t gbytes) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);  // A 16K | B 32K | ring 4 x 32K
  __shared__ uint64_t mbar[2], full[kSlots], mma_bar[2];
  __shared__ uint32_t tsh;
  __shared__ volatile int stop;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int side_warps = group ? 4 : 1, side_thr = 32 * side_warps;
  uint16_t* h = (uint16_t*)sm;
  for (int i = threadIdx.x; i < 24576; i += blockDim.x) h[i] = (uint16_t)(0x3F80 | (i & 0x7F));
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    const uint32_t cnt = method == 1 ? side_warps : side_thr;
    mbar_init(&mbar[0], cnt);
    mbar_init(&mbar[1], cnt);
    for (int i = 0; i < kSlots; ++i) mbar_init(&full[i], 1);
    mbar_init(&mma_bar[0], 1);
    mbar_init(&mma_bar[1], 1);
    stop = 0;
    fence_barrier_init();
  }
  if (warp == 0) {
    tmem_alloc(&tsh, 256);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  const bool sideA = group ? (warp >= 4 && warp < 8) : (warp == 4);
  const bool sideB = group ? (warp >= 8 && warp < 12) : (warp == 5);

  if (warp == 0 && bg) {  // ---- background: tcgen05.mma at full rate ----
    const uint32_t sa = smem_u32(sm), sb = sa + 16384;
    uint64_t ad[4], bd[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ad[k] = make_sdesc_sw128(sa + 32 * k);
      bd[k] = make_sdesc_sw128(sb + 32 * k);
    }
    const uint32_t idesc = make_idesc_bf16(128, 256);
    uint32_t ph0 = 0, ph1 = 0;
    long long n = 0, t0 = clock64();
    int bt = 0;
    for (;; ++bt) {
#pragma unroll 1
      for (int i = 0; i < 16; ++i) {
        if (elect_one()) {
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_ss(tbase, ad[k], bd[k], idesc, 1);
        }
        __syncwarp();
      }
      n += 64;
      if (elect_one()) mma_commit(&mma_bar[bt & 1]);
      __syncwarp();
      if (bt > 0) {
        if (bt & 1) { mbar_wait(&mma_bar[0], ph0); ph0 ^= 1; } else { mbar_wait(&mma_bar[1], ph1); ph1 ^= 1; }
      }
      if (stop) break;
    }
    if (bt & 1) mbar_wait(&mma_bar[1], ph1); else mbar_wait(&mma_bar[0], ph0);
    long long t1 = clock64();
    if (lane == 0) {
      out[2] = n;
      out[3] = t1 - t0;
    }
  } else if (warp == 1 && bg) {  // ---- background: TMA (bulk copy) stream ----
    if (lane == 0) {
      uint32_t ph[kSlots] = {0, 0, 0, 0};
      bool pending[kSlots];
      size_t off = 0;
      long long n = 0, t0 = clock64();
      for (int s = 0; s < kSlots; ++s) {
        mbar_arrive_expect_tx(&full[s], kSlot);
        bulk_g2s(sm + 49152 + s * kSlot, gsrc + off, kSlot, &full[s]);
        pending[s] = true;
        off += kSlot;
        ++n;
      }
      for (int s = 0;; s = (s + 1) % kSlots) {
        mbar_wait(&full[s], ph[s]);
        ph[s] ^= 1;
        pending[s] = false;
        if (stop) break;
        if (off + kSlot > gbytes) off = 0;
        mbar_arrive_expect_tx(&full[s], kSlot);
        bulk_g2s(sm + 49152 + s * kSlot, gsrc + off, kSlot, &full[s]);
        pending[s] = true;
        off += kSlot;
        ++n;
      }
      for (int s = 0; s < kSlots; ++s)  // drain the copies still in flight
        if (pending[s]) mbar_wait(&full[s], ph[s]);
      long long t1 = clock64();
      out[4] = n * kSlot;
      out[5] = t1 - t0;
    }
  } else if (sideA) {
    long long t0 = 0;
#pragma unroll 1
    for (int r = 0; r < kW + kR; ++r) {
      if (r == kW) t0 = clock64();
      if (method == 0) {
        named_bar_arrive(1, 2 * side_thr);
        named_bar_sync(2, 2 * side_thr);
      } else {
        if (method == 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&mbar[0]);
        } else {
          mbar_arrive(&mbar[0]);
        }
        mbar_wait(&mbar[1], r & 1);
      }
    }
    long long t1 = clock64();
    if (threadIdx.x == 128) {
      out[0] = t1 - t0;
      stop = 1;
    }
  } else if (sideB) {
#pragma unroll 1
    for (int r = 0; r < kW + kR; ++r) {
      if (method == 0) {
        named_bar_sync(1, 2 * side_thr);
        named_bar_arrive(2, 2 * side_thr);
      } else {
        mbar_wait(&mbar[0], r & 1);
        if (method == 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&mbar[1]);
        } else {
          mbar_arrive(&mbar[1]);
        }
      }
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 256);
}

int main() {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("handoff");
  const double mhz = measure_mhz();
  printf("clock %.0f MHz\n", mhz);
  const size_t gbytes = 1ull << 30;
  uint8_t* g;
  CK(cudaMalloc(&g, gbytes));
  CK(cudaMemset(g, 1, gbytes));
  long long* d;
  CK(cudaMalloc(&d, 8 * 8));
  const int smem = 49152 + kSlots * kSlot + 1024;
  CK(cudaFuncSetAttribute(k_handoff, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const char* mname[] = {"named bar.arrive/bar.sync", "mbarrier, 1 arrive/warp", "mbarrier, 1 arrive/thread"};
  const char* gname[] = {"warp <-> warp", "warpgroup <-> warpgroup"};
  for (int bg = 0; bg <= 1; ++bg)
    for (int group = 0; group <= 1; ++group)
      for (int method = 0; method <= 2; ++method) {
        std::vector<double> rt, mma, tma;
        for (int rep = 0; rep < 7; ++rep) {
          CK(cudaMemset(d, 0, 64));
          k_handoff<<<1, kThreads, smem>>>(d, method, group, bg, g, gbytes);
          CK(cudaDeviceSynchronize());
          long long hst[8];
          CK(cudaMemcpy(hst, d, 64, cudaMemcpyDeviceToHost));
          rt.push_back((double)hst[0] / kR);
          if (bg) {
            mma.push_back((double)hst[3] / hst[2]);
            tma.push_back((double)hst[4] / hst[5]);
          }
        }
        Stat s = stat_of(rt);
        printf("%-24s %-26s bg=%d | round trip %7.1f cyc [%6.1f-%6.1f] | %.1f handoffs/us at %.0f MHz", gname[group],
               mname[method], bg, s.med, s.lo, s.hi, 2.0 * mhz / s.med, mhz);
        if (bg) {
          Stat m = stat_of(mma), t = stat_of(tma);
          printf(" | bg: %.1f cyc/MMA, TMA %.1f B/clk", m.med, t.med);
        }
        printf("\n");
      }
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
