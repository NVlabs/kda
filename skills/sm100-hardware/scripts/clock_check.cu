// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// clock_check.cu: does a profiler-held clock lock hold, and what does it cost?
//  (a) does an ncu clock lock persist through CUDA-graph replays and host idle?
//  (b) SM clock vs time while every SM runs back-to-back tcgen05.mma (M=128, N=256, K=16, BF16) for >= 1 s
//  (c) per-launch cost of eager launches vs graph replay (run plain and under the ncu wrapper)
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o clock_check clock_check.cu
// Run:   ./clock_check  (plain), or  ./lock.sh base ./clock_check  /  ./lock.sh boost ./clock_check  (fixed SM clock)
// Recorded GB300 output: recorded/clock_check.out.
// Fixed after the recorded run: the clock sampler keeps a slot for its final sample and long runs are refused;
// the recorded path (2 s, 10 ms samples) is unchanged.
#include "micro.cuh"
#include <chrono>
#include <thread>

// ---- (a), (c): spin kernel that reports its own clock and duration ----
__global__ void spin_rec(double* mhz, unsigned long long* dur_ns, int* ctr, long long cycles) {
  long long c0 = clock64();
  uint64_t t0 = gtimer();
  while (clock64() - c0 < cycles) {
  }
  long long c1 = clock64();
  uint64_t t1 = gtimer();
  if (threadIdx.x == 0) {
    int s = atomicAdd(ctr, 1) & 4095;
    mhz[s] = t1 > t0 ? (double)(c1 - c0) * 1e3 / (double)(t1 - t0) : 0.0;
    dur_ns[s] = t1 - t0;
  }
}

// ---- (b): sustained tcgen05 load on every SM + clock sampler ----
constexpr int kMaxSamp = 1024;
__global__ void __launch_bounds__(64, 1)
    tc_load(ulonglong2* samp, int* nsamp, unsigned long long* nmma, uint64_t run_ns, uint64_t samp_ns) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bar[2];
  __shared__ uint32_t tsh;
  __shared__ volatile int done;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // A: 128 rows x 128 B, B: 256 rows x 128 B; random bf16 in +-[0.5, 2)
  uint16_t* h = (uint16_t*)sm;
  for (int i = threadIdx.x; i < (16384 + 32768) / 2; i += blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    h[i] = (uint16_t)((x & 0x8000) | ((126 + ((x >> 7) & 1)) << 7) | (x & 0x7F));
  }
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    mbar_init(&bar[0], 1);
    mbar_init(&bar[1], 1);
    done = 0;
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
  if (warp == 0) {  // whole warp runs the loop; one elected lane issues (production pattern)
    const uint32_t sa = smem_u32(sm), sb = sa + 16384;
    uint64_t ad[4], bd[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ad[k] = make_sdesc_sw128(sa + 32 * k);
      bd[k] = make_sdesc_sw128(sb + 32 * k);
    }
    const uint32_t idesc = make_idesc_bf16(128, 256);
    const uint64_t g0 = gtimer();
    unsigned long long n = 0;
    uint32_t ph0 = 0, ph1 = 0;
    int b = 0;
    bool first = true;
    for (;;) {
#pragma unroll 1
      for (int i = 0; i < 16; ++i) {
        if (elect_one()) {
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_ss(tbase, ad[k], bd[k], idesc, 1);
        }
        __syncwarp();
      }
      n += 64;
      if (elect_one()) mma_commit(&bar[b]);
      __syncwarp();
      if (!first) {  // wait for the previous batch: keeps 64-128 MMAs queued
        if (b) { mbar_wait(&bar[0], ph0); ph0 ^= 1; } else { mbar_wait(&bar[1], ph1); ph1 ^= 1; }
      }
      first = false;
      b ^= 1;
      if (gtimer() - g0 > run_ns) break;
    }
    if (b) mbar_wait(&bar[0], ph0); else mbar_wait(&bar[1], ph1);
    if (lane == 0) {
      nmma[blockIdx.x] = n;
      done = 1;
    }
    __syncwarp();
  } else if (warp == 1 && lane == 0) {
    int k = 0;
    uint64_t next = gtimer();
    while (!done && k < kMaxSamp - 1) {  // keep the last slot for the final sample
      uint64_t t = gtimer();
      if (t >= next) {
        long long c = clock64();
        samp[blockIdx.x * kMaxSamp + k++] = make_ulonglong2(t, (unsigned long long)c);
        next = t + samp_ns;
      }
      __nanosleep(2000);
    }
    samp[blockIdx.x * kMaxSamp + k++] = make_ulonglong2(gtimer(), (unsigned long long)clock64());
    nsamp[blockIdx.x] = k;
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 256);
}

int main(int argc, char** argv) {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("clock_check");
  printf("start clock %.0f MHz\n", measure_mhz());
  int sms;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  double* d_mhz;
  unsigned long long* d_dur;
  int* d_ctr;
  CK(cudaMalloc(&d_mhz, 4096 * sizeof(double)));
  CK(cudaMalloc(&d_dur, 4096 * 8));
  CK(cudaMalloc(&d_ctr, 4));
  std::vector<double> mhz(4096);
  std::vector<unsigned long long> dur(4096);
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  auto reset = [&]() { CK(cudaMemset(d_ctr, 0, 4)); CK(cudaDeviceSynchronize()); };
  auto fetch = [&](int n) {
    CK(cudaMemcpy(mhz.data(), d_mhz, n * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dur.data(), d_dur, n * 8, cudaMemcpyDeviceToHost));
  };
  auto capture = [&](int nodes, long long cyc) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) spin_rec<<<1, 32, 0, s>>>(d_mhz, d_dur, d_ctr, cyc);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    return ge;
  };

  // ---------- (a) lock through graph replays ----------
  {
    const int G = 20, R = 100;
    cudaGraphExec_t ge = capture(G, 200000);
    CK(cudaGraphLaunch(ge, s));  // warm-up
    CK(cudaStreamSynchronize(s));
    std::vector<double> all;
    for (int r = 0; r < R; ++r) {
      if (r % 40 == 0) reset();
      CK(cudaGraphLaunch(ge, s));
      CK(cudaStreamSynchronize(s));
      fetch(G * (r % 40 + 1));
      for (int i = 0; i < G; ++i) all.push_back(mhz[(r % 40) * G + i]);
    }
    Stat st = stat_of(all);
    printf("(a) graph replay: %d replays x %d spin nodes (200k cycles each): clock MHz median %.1f min %.1f max %.1f\n",
           R, G, st.med, st.lo, st.hi);
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    reset();
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    fetch(G);
    std::vector<double> v(mhz.begin(), mhz.begin() + G);
    st = stat_of(v);
    printf("(a) after 1 s host idle, first replay: clock MHz median %.1f min %.1f max %.1f (first node %.1f)\n", st.med,
           st.lo, st.hi, mhz[0]);
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    reset();
    spin_rec<<<1, 32, 0, s>>>(d_mhz, d_dur, d_ctr, 200000);
    CK(cudaStreamSynchronize(s));
    fetch(1);
    printf("(a) after 1 s host idle, one eager launch: clock %.1f MHz\n", mhz[0]);
    CK(cudaGraphExecDestroy(ge));
  }

  // ---------- (c) per-launch cost, eager vs graph ----------
  for (long long cyc : {0LL, 20000LL}) {
    const int L = 200, REP = 7;
    cudaGraphExec_t ge = capture(L, cyc);
    cudaGraphExec_t ge1 = capture(1, cyc);
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    std::vector<double> eag, gra, eag1, gra1, kin;
    float ms;
    for (int r = 0; r < REP; ++r) {
      reset();
      CK(cudaEventRecord(e0, s));
      for (int i = 0; i < L; ++i) spin_rec<<<1, 32, 0, s>>>(d_mhz, d_dur, d_ctr, cyc);
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      CK(cudaEventElapsedTime(&ms, e0, e1));
      eag.push_back(ms * 1e3 / L);
      fetch(L);
      for (int i = 0; i < L; ++i) kin.push_back(dur[i] * 1e-3);
      reset();
      CK(cudaEventRecord(e0, s));
      CK(cudaGraphLaunch(ge, s));
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      CK(cudaEventElapsedTime(&ms, e0, e1));
      gra.push_back(ms * 1e3 / L);
      for (int i = 0; i < 20; ++i) {
        CK(cudaEventRecord(e0, s));
        spin_rec<<<1, 32, 0, s>>>(d_mhz, d_dur, d_ctr, cyc);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        eag1.push_back(ms * 1e3);
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(ge1, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        gra1.push_back(ms * 1e3);
      }
    }
    Stat k = stat_of(kin), a = stat_of(eag), b = stat_of(gra), a1 = stat_of(eag1), b1 = stat_of(gra1);
    printf("(c) spin %lld cycles: in-kernel %.2f us | back-to-back x%d per launch: eager %.2f [%.2f-%.2f] us, graph "
           "%.2f [%.2f-%.2f] us | single launch between events: eager %.2f [%.2f-%.2f] us, 1-node graph %.2f "
           "[%.2f-%.2f] us\n",
           cyc, k.med, L, a.med, a.lo, a.hi, b.med, b.lo, b.hi, a1.med, a1.lo, a1.hi, b1.med, b1.lo, b1.hi);
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphExecDestroy(ge1));
  }

  // ---------- (b) sustained tcgen05 on every SM ----------
  {
    const uint64_t run_ns = argc > 1 ? (uint64_t)atoll(argv[1]) * 1000000ull : 2000000000ull;
    const uint64_t samp_ns = 10000000ull;  // 10 ms
    if (run_ns / samp_ns + 2 > (uint64_t)kMaxSamp) {
      printf("run too long for %d samples per CTA\n", kMaxSamp);
      return 1;
    }
    ulonglong2* d_s;
    int* d_n;
    unsigned long long* d_m;
    CK(cudaMalloc(&d_s, (size_t)sms * kMaxSamp * sizeof(ulonglong2)));
    CK(cudaMalloc(&d_n, sms * 4));
    CK(cudaMalloc(&d_m, sms * 8));
    const int smem = 150 * 1024;  // forces one CTA per SM
    CK(cudaFuncSetAttribute(tc_load, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CK(cudaEventRecord(e0, s));
    tc_load<<<sms, 64, smem, s>>>(d_s, d_n, d_m, run_ns, samp_ns);
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    std::vector<ulonglong2> hs((size_t)sms * kMaxSamp);
    std::vector<int> hn(sms);
    std::vector<unsigned long long> hm(sms);
    CK(cudaMemcpy(hs.data(), d_s, hs.size() * sizeof(ulonglong2), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hn.data(), d_n, sms * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hm.data(), d_m, sms * 8, cudaMemcpyDeviceToHost));
    unsigned long long tot = 0;
    for (int i = 0; i < sms; ++i) tot += hm[i];
    double flops = (double)tot * 2.0 * 128 * 256 * 16;
    printf("(b) tcgen05 M128 N256 K16 BF16 on %d SMs for %.0f ms: %.1f TFLOPS (event-timed)\n", sms, ms,
           flops / (ms * 1e-3) / 1e12);
    // global time base = earliest first sample
    uint64_t T0 = ~0ull;
    for (int c = 0; c < sms; ++c)
      if (hn[c] > 0) T0 = std::min(T0, (uint64_t)hs[(size_t)c * kMaxSamp].x);
    printf("(b) clock vs time, 100 ms windows (MHz over CTAs: median / min / max):\n");
    for (int w = 0;; ++w) {
      uint64_t wa = T0 + (uint64_t)w * 100000000ull, wb = wa + 100000000ull;
      std::vector<double> v;
      for (int c = 0; c < sms; ++c) {
        const ulonglong2* p = &hs[(size_t)c * kMaxSamp];
        int ia = -1, ib = -1;
        for (int k = 0; k < hn[c]; ++k) {
          if (ia < 0 && p[k].x >= wa) ia = k;
          if (p[k].x <= wb) ib = k;
        }
        if (ia >= 0 && ib > ia) v.push_back((double)(p[ib].y - p[ia].y) * 1e3 / (double)(p[ib].x - p[ia].x));
      }
      if (v.empty()) break;
      Stat st = stat_of(v);
      printf("  t=%4d-%4d ms: %.1f / %.1f / %.1f  (%zu CTAs)\n", w * 100, w * 100 + 100, st.med, st.lo, st.hi,
             v.size());
    }
    std::vector<double> cyc_per_mma;
    for (int c = 0; c < sms; ++c) {
      const ulonglong2* p = &hs[(size_t)c * kMaxSamp];
      if (hn[c] > 1 && hm[c]) cyc_per_mma.push_back((double)(p[hn[c] - 1].y - p[0].y) / hm[c]);
    }
    Stat cs = stat_of(cyc_per_mma);
    printf("(b) cycles per MMA per SM over the run: median %.1f min %.1f max %.1f\n", cs.med, cs.lo, cs.hi);
  }
  printf("end clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
