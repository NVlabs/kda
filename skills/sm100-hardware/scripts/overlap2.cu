// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// overlap2.cu: follow-up to overlap.cu. A full-rate FFMA stream in 8 warps stalled a tcgen05.mma stream in warp 0
// (MMA x1.98, FFMA x1.00). Which resource? Varies one thing at a time:
//   op        : ffma8 (8 independent FFMA chains), ffma2 (2 chains: latency-bound, lower rate), imad8 (IMAD x*x+c),
//               lop8 (LOP3/SHF integer chain), hfma8 (HFMA2.BF16)
//   placement : which warps run the op (warp w sits on SM sub-partition w % 4; the MMA warp 0 is on sub-partition 0)
//   head      : the MMA warp queues 128 MMAs before the workers start (does queued work still execute?)
//   mma       : N=256 A smem (12 KB smem per MMA) or N=64 A tmem (2 KB smem per MMA, 32 cycles)
// The MMA warp also records the cycles it spends in its issue loops (issue) vs waiting on commits (wait).
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o overlap2 overlap2.cu
// Run:   ./overlap2  (plain), or  ./lock.sh base ./overlap2  /  ./lock.sh boost ./overlap2  (fixed SM clock)
// Recorded GB300 output: recorded/overlap2.out.
#include "micro.cuh"

enum { OP_FFMA8 = 0, OP_FFMA2, OP_IMAD8, OP_LOP8, OP_HFMA8, OP_N };
static const char* kOpName[] = {"ffma8", "ffma2", "imad8", "lop8", "hfma8"};
constexpr int kThreads = 512;

__global__ void __launch_bounds__(kThreads, 1) k_ov2(long long* out, unsigned* sink, int mma_mode, int op,
                                                     unsigned mask, int nmma, int iters, int head) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bar[2];
  __shared__ uint32_t tsh;
  __shared__ volatile int go;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint16_t* h = (uint16_t*)sm;
  for (int i = threadIdx.x; i < 24576; i += blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    h[i] = (uint16_t)((x & 0x8000) | ((126 + ((x >> 7) & 1)) << 7) | (x & 0x7F));
  }
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    mbar_init(&bar[0], 1);
    mbar_init(&bar[1], 1);
    go = head ? 0 : 1;
    fence_barrier_init();
  }
  if (warp == 0) {
    tmem_alloc(&tsh, 512);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  if (warp < 4) {  // A for the A-in-TMEM mode: columns 256..287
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
  __syncthreads();
  tc_fence_after();

  if (warp == 0 && mma_mode) {
    long long t0 = clock64(), tis = 0, twt = 0;
    const uint32_t sa = smem_u32(sm), sb = sa + 16384;
    uint64_t ad[4], bd[4];
    uint32_t at[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ad[k] = make_sdesc_sw128(sa + 32 * k);
      bd[k] = make_sdesc_sw128(sb + 32 * k);
      at[k] = tbase + 256 + 8 * k;
    }
    const uint32_t idesc = make_idesc_bf16(128, mma_mode == 1 ? 256 : 64);
    uint32_t ph0 = 0, ph1 = 0;
#pragma unroll 1
    for (int bt = 0; bt < nmma / 64; ++bt) {
      long long ta = clock64();
#pragma unroll 1
      for (int i = 0; i < 16; ++i) {
        if (elect_one()) {
          if (mma_mode == 1) {
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_ss(tbase, ad[k], bd[k], idesc, 1);
          } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_ts(tbase, at[k], bd[k], idesc, 1);
          }
        }
        __syncwarp();
      }
      if (elect_one()) mma_commit(&bar[bt & 1]);
      __syncwarp();
      long long tb = clock64();
      tis += tb - ta;
      if (bt == 1 && lane == 0) go = 1;  // head start: 128 MMAs queued before the workers begin
      if (bt > 0) {
        if (bt & 1) { mbar_wait(&bar[0], ph0); ph0 ^= 1; } else { mbar_wait(&bar[1], ph1); ph1 ^= 1; }
      }
      twt += clock64() - tb;
    }
    long long tw = clock64();
    if ((nmma / 64) & 1) mbar_wait(&bar[0], ph0); else mbar_wait(&bar[1], ph1);
    long long t1 = clock64();
    twt += t1 - tw;
    if (lane == 0) {
      out[0] = t0;
      out[1] = t1;
      out[2] = tis;
      out[3] = twt;
    }
  } else if (warp > 0 && ((mask >> warp) & 1)) {
    while (!go) __nanosleep(100);
    unsigned acc = 0;
    long long t0 = clock64();
    if (op == OP_FFMA8 || op == OP_FFMA2) {
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = (float)(threadIdx.x + j) * 1e-3f;
      if (op == OP_FFMA8) {
#pragma unroll 4
        for (int i = 0; i < iters; ++i) {
#pragma unroll
          for (int j = 0; j < 8; ++j) x[j] = fmaf(x[j], 0.9999f, 1e-4f);
        }
      } else {
#pragma unroll 4
        for (int i = 0; i < iters; ++i) {
#pragma unroll
          for (int j = 0; j < 2; ++j) x[j] = fmaf(x[j], 0.9999f, 1e-4f);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= __float_as_uint(x[j]);
    } else if (op == OP_IMAD8) {
      unsigned x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = threadIdx.x * 7 + j;
#pragma unroll 4
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = x[j] * x[j] + 1013904223u;  // non-linear: the compiler cannot fold iterations
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= x[j];
    } else if (op == OP_LOP8) {
      unsigned x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = threadIdx.x * 7 + j;
#pragma unroll 4
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = (x[j] ^ (x[j] >> 7)) ^ 0x9E3779B9u;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= x[j];
    } else if (op == OP_HFMA8) {
      __nv_bfloat162 x[8];
      const __nv_bfloat162 a = __halves2bfloat162(__float2bfloat16(0.999f), __float2bfloat16(0.999f));
      const __nv_bfloat162 b = __halves2bfloat162(__float2bfloat16(1e-3f), __float2bfloat16(1e-3f));
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = __halves2bfloat162(__float2bfloat16(0.1f * j), __float2bfloat16(0.2f));
#pragma unroll 4
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = __hfma2(x[j], a, b);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= *reinterpret_cast<unsigned*>(&x[j]);
    }
    long long t1 = clock64();
    if (acc == 0x12345678u) sink[threadIdx.x] = acc;
    if (lane == 0) {
      out[8 + warp] = t0;
      out[24 + warp] = t1;
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 512);
}

static long long* d_out;
static unsigned* d_sink;
static const int kSmem = 49 * 1024 + 1024;
struct R {
  double mma, wrk, iss, wt;
};
R once(int mma_mode, int op, unsigned mask, int nmma, int iters, int head) {
  CK(cudaMemset(d_out, 0, 64 * 8));
  k_ov2<<<1, kThreads, kSmem>>>(d_out, d_sink, mma_mode, op, mask, nmma, iters, head);
  CK(cudaDeviceSynchronize());
  long long h[64];
  CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
  long long ws = LLONG_MAX, we = 0;
  for (int w = 1; w < 16; ++w)
    if ((mask >> w) & 1) {
      ws = std::min(ws, h[8 + w]);
      we = std::max(we, h[24 + w]);
    }
  return {mma_mode ? (double)(h[1] - h[0]) : 0, mask ? (double)(we - ws) : 0, (double)h[2], (double)h[3]};
}
R med(int mma_mode, int op, unsigned mask, int nmma, int iters, int head) {
  std::vector<double> a, b, c, d;
  for (int r = 0; r < 5; ++r) {
    R x = once(mma_mode, op, mask, nmma, iters, head);
    a.push_back(x.mma);
    b.push_back(x.wrk);
    c.push_back(x.iss);
    d.push_back(x.wt);
  }
  return {stat_of(a).med, stat_of(b).med, stat_of(c).med, stat_of(d).med};
}

void config(const char* tag, int mma_mode, int op, unsigned mask, int head) {
  const int nmma = mma_mode == 1 ? 4096 : 16384;
  R m = med(mma_mode, op, 0, nmma, 0, 0);
  R c = med(0, op, mask, 0, 1024, 0);
  int iters = ((int)(1024.0 * m.mma / c.wrk) + 7) & ~7;
  R w = med(0, op, mask, 0, iters, 0);
  R t = med(mma_mode, op, mask, nmma, iters, head);
  int nw = __builtin_popcount(mask);
  const double opt = op == OP_FFMA2 ? 2 : (op == OP_HFMA8 ? 16 : 8);  // per thread per iteration (hfma: 2 lanes)
  printf("%-12s op %-5s warps %2d mask 0x%04x mma %s head %d | MMA alone %.2f cyc/MMA (issue %.0f) | %s alone %.1f /clk/SM | "
         "together: MMA %.2f cyc/MMA x%.3f (issue %.0f, wait %.0f), %s %.1f /clk/SM x%.3f\n",
         tag, kOpName[op], nw, mask, mma_mode == 1 ? "N256-Asmem" : "N64-Atmem ", head, m.mma / nmma, m.iss, kOpName[op],
         opt * iters * nw * 32 / w.wrk, t.mma / nmma, t.mma / m.mma, t.iss, t.wt, kOpName[op],
         opt * iters * nw * 32 / t.wrk, t.wrk / w.wrk);
}

int main() {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("overlap2");
  printf("clock %.0f MHz\n", measure_mhz());
  CK(cudaMalloc(&d_out, 64 * 8));
  CK(cudaMalloc(&d_sink, kThreads * 4));
  CK(cudaFuncSetAttribute(k_ov2, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  once(1, 0, 0, 256, 0, 0);
  const unsigned ALL2 = 0x0FF0, ALL1 = 0x00F0, NO0 = 0x0EE0, ONLY0 = 0x0110, ONE0 = 0x0010, ONE1 = 0x0020,
                 ALL3 = 0xFFF0, NO0_3 = 0xEEE0;
  for (int op = 0; op < OP_N; ++op) config("pipe", 1, op, ALL2, 0);
  config("placement", 1, OP_FFMA8, ALL1, 0);
  config("placement", 1, OP_FFMA8, ALL3, 0);
  config("placement", 1, OP_FFMA8, NO0, 0);
  config("placement", 1, OP_FFMA8, NO0_3, 0);
  config("placement", 1, OP_FFMA8, ONLY0, 0);
  config("placement", 1, OP_FFMA8, ONE0, 0);
  config("placement", 1, OP_FFMA8, ONE1, 0);
  config("placement", 1, OP_IMAD8, NO0, 0);
  config("placement", 1, OP_IMAD8, ONLY0, 0);
  config("head", 1, OP_FFMA8, ALL2, 1);
  config("mma-kind", 2, OP_FFMA8, ALL2, 0);
  config("mma-kind", 2, OP_FFMA8, NO0, 0);
  config("mma-kind", 2, OP_FFMA2, ALL2, 0);
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
