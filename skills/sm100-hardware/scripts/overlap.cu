// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// overlap.cu: does CUDA-core / MUFU / TMEM-load work slow down beside a full-rate tcgen05.mma stream
// in the same CTA (Hopper: register-writing instructions beside wgmma run ~2x slower)?
// One CTA of 12 warps on one SM. Warp 0: one elected lane issues tcgen05.mma M=128 N=256 K=16 BF16 (A, B in smem,
// D in TMEM columns 0..255), 64 per commit, two commits in flight. Warps 4..11 (two per SM sub-partition) run one of:
//   ffma : 8 independent FFMA chains per thread
//   mufu : 8 independent MUFU.EX2 chains per thread (ex2.approx.ftz, input negated so it stays in range)
//   deq  : int4 -> bf16x2 dequant mix per 32-bit word: LOP3, SHF, HADD2.BF16 x2, HFMA2.BF16, PRMT, F2FP pack, 4 chains
//   tld  : tcgen05.ld 32x32b.x32 (4 KB per warp) from TMEM columns 256..511 + wait::ld, XOR-consumed
// Each work runs alone, the MMA stream runs alone, then both together. Iteration counts are calibrated so that each
// work alone takes about as long as the MMA stream alone.
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o overlap overlap.cu
// Run:   ./overlap  (plain), or  ./lock.sh base ./overlap  /  ./lock.sh boost ./overlap  (fixed SM clock)
// Recorded GB300 output: recorded/overlap.out.
#include "micro.cuh"

enum { W_NONE = 0, W_FFMA, W_MUFU, W_DEQ, W_TLD };
static const char* kWorkName[] = {"none", "ffma", "mufu", "deq", "tld"};
constexpr int kWorkers = 8, kThreads = 384;

DEVI float ex2_neg(float x) {  // no CUDA C++ entry point for a bare ex2.approx.ftz.f32
  float y;
  asm volatile("{\n\t.reg .f32 t;\n\tneg.f32 t, %1;\n\tex2.approx.ftz.f32 %0, t;\n}" : "=f"(y) : "f"(x));
  return y;
}

__global__ void __launch_bounds__(kThreads, 1)
    k_overlap(long long* out, unsigned* sink, int do_mma, int work, int nmma, int iters, float fa, float fb) {
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t bar[2];
  __shared__ uint32_t tsh;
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

  if (warp == 0 && do_mma) {
    long long t0 = clock64();
    const uint32_t sa = smem_u32(sm), sb = sa + 16384;
    uint64_t ad[4], bd[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ad[k] = make_sdesc_sw128(sa + 32 * k);
      bd[k] = make_sdesc_sw128(sb + 32 * k);
    }
    const uint32_t idesc = make_idesc_bf16(128, 256);
    uint32_t ph0 = 0, ph1 = 0;
#pragma unroll 1
    for (int bt = 0; bt < nmma / 64; ++bt) {
#pragma unroll 1
      for (int i = 0; i < 16; ++i) {
        if (elect_one()) {
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_ss(tbase, ad[k], bd[k], idesc, 1);
        }
        __syncwarp();
      }
      if (elect_one()) mma_commit(&bar[bt & 1]);
      __syncwarp();
      if (bt > 0) {
        if (bt & 1) { mbar_wait(&bar[0], ph0); ph0 ^= 1; } else { mbar_wait(&bar[1], ph1); ph1 ^= 1; }
      }
    }
    if ((nmma / 64) & 1) mbar_wait(&bar[0], ph0); else mbar_wait(&bar[1], ph1);
    long long t1 = clock64();
    if (lane == 0) {
      out[0] = t0;
      out[1] = t1;
    }
  } else if (warp >= 4 && work != W_NONE) {
    const int wi = warp - 4;
    unsigned acc = 0;
    long long t0 = clock64();
    if (work == W_FFMA) {
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = (float)(threadIdx.x + j) * 1e-3f;
#pragma unroll 4
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fmaf(x[j], fa, fb);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= __float_as_uint(x[j]);
    } else if (work == W_MUFU) {
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = (float)(threadIdx.x + j) * 1e-3f;
#pragma unroll 4
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = ex2_neg(x[j]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) acc ^= __float_as_uint(x[j]);
    } else if (work == W_DEQ) {
      uint32_t w[4];
      __nv_bfloat162 a2[4];
      const __nv_bfloat162 magic = __halves2bfloat162(__float2bfloat16(136.f), __float2bfloat16(136.f));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        w[j] = threadIdx.x * 0x9E3779B9u + j;
        a2[j] = __halves2bfloat162(__float2bfloat16(0.f), __float2bfloat16(0.f));
      }
#pragma unroll 2
      for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t lo = (w[j] & 0x000F000Fu) | 0x43004300u;
          uint32_t hi = ((w[j] >> 4) & 0x000F000Fu) | 0x43004300u;
          __nv_bfloat162 p = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&lo), magic);
          __nv_bfloat162 q = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&hi), magic);
          a2[j] = __hfma2(p, q, a2[j]);
          __nv_bfloat162 c = __floats2bfloat162_rn(__uint_as_float(w[j]), __uint_as_float(lo));
          w[j] = __byte_perm(w[j], *reinterpret_cast<uint32_t*>(&a2[j]), 0x6152) ^ *reinterpret_cast<uint32_t*>(&c);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) acc ^= w[j] ^ *reinterpret_cast<uint32_t*>(&a2[j]);
    } else if (work == W_TLD) {
      const uint32_t tq = tbase + ((uint32_t)(32 * (warp & 3)) << 16) + 256;
#pragma unroll 1
      for (int i = 0; i < iters; ++i) {
        uint32_t r[32];
        tmem_ld32(tq + ((i * 32) & 255), r);
        tmem_ld_wait();
#pragma unroll
        for (int c = 0; c < 32; ++c) acc ^= r[c];
      }
    }
    long long t1 = clock64();
    if (acc == 0x12345678u) sink[threadIdx.x] = acc;  // consume
    if (lane == 0) {
      out[2 + wi] = t0;
      out[2 + kWorkers + wi] = t1;
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 512);
}

struct Res {
  double mma, wrk, tot;
};
static long long* d_out;
static unsigned* d_sink;
static const int kSmem = 49 * 1024 + 1024;

Res run_once(int do_mma, int work, int nmma, int iters) {
  CK(cudaMemset(d_out, 0, 32 * 8));
  k_overlap<<<1, kThreads, kSmem>>>(d_out, d_sink, do_mma, work, nmma, iters, 0.9999f, 1e-4f);
  CK(cudaDeviceSynchronize());
  long long h[32];
  CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
  long long ws = LLONG_MAX, we = 0;
  for (int i = 0; i < kWorkers; ++i) {
    ws = std::min(ws, h[2 + i]);
    we = std::max(we, h[2 + kWorkers + i]);
  }
  Res r{0, 0, 0};
  long long s = LLONG_MAX, e = 0;
  if (do_mma) {
    r.mma = (double)(h[1] - h[0]);
    s = std::min(s, h[0]);
    e = std::max(e, h[1]);
  }
  if (work) {
    r.wrk = (double)(we - ws);
    s = std::min(s, ws);
    e = std::max(e, we);
  }
  r.tot = (double)(e - s);
  return r;
}
Res run_med(int do_mma, int work, int nmma, int iters, Res* lo, Res* hi) {
  std::vector<double> a, b, c;
  for (int r = 0; r < 7; ++r) {
    Res x = run_once(do_mma, work, nmma, iters);
    a.push_back(x.mma);
    b.push_back(x.wrk);
    c.push_back(x.tot);
  }
  Stat sa = stat_of(a), sb = stat_of(b), sc = stat_of(c);
  if (lo) *lo = {sa.lo, sb.lo, sc.lo};
  if (hi) *hi = {sa.hi, sb.hi, sc.hi};
  return {sa.med, sb.med, sc.med};
}

int main() {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("overlap");
  printf("clock %.0f MHz\n", measure_mhz());
  CK(cudaMalloc(&d_out, 32 * 8));
  CK(cudaMalloc(&d_sink, kThreads * 4));
  CK(cudaFuncSetAttribute(k_overlap, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  const int nmma = 4096;
  run_once(1, 0, 256, 0);  // warm-up
  Res lo, hi;
  Res m = run_med(1, 0, nmma, 0, &lo, &hi);
  printf("MMA alone: %d MMAs in %.0f cycles [%.0f-%.0f] = %.2f cyc/MMA\n", nmma, m.mma, lo.mma, hi.mma, m.mma / nmma);
  // per-iteration ops per thread, to express rates
  const double ops_per_iter[] = {0, 8, 8, 4, 32};  // ffma, ex2, words, 32-bit TMEM values
  for (int w = W_FFMA; w <= W_TLD; ++w) {
    Res c = run_med(0, w, 0, 1024, nullptr, nullptr);
    int iters = (int)(1024.0 * m.mma / c.wrk);
    iters = (iters + 7) & ~7;
    Res wa = run_med(0, w, 0, iters, &lo, &hi);
    Res wl = lo, wh = hi;
    Res tg = run_med(1, w, nmma, iters, &lo, &hi);
    const double rate_alone = ops_per_iter[w] * iters * kWorkers * 32 / wa.wrk;
    const double rate_tog = ops_per_iter[w] * iters * kWorkers * 32 / tg.wrk;
    printf("%-5s iters %6d | alone: work %.0f [%.0f-%.0f] cyc (%.2f /clk/SM), MMA %.0f | together: work %.0f [%.0f-%.0f] "
           "(%.2f /clk/SM), MMA %.0f [%.0f-%.0f] (%.2f cyc/MMA), span %.0f | work x%.3f, MMA x%.3f | together/max(alone) "
           "%.3f, together/sum(alone) %.3f\n",
           kWorkName[w], iters, wa.wrk, wl.wrk, wh.wrk, rate_alone, m.mma, tg.wrk, lo.wrk, hi.wrk, rate_tog, tg.mma, lo.mma,
           hi.mma, tg.mma / nmma, tg.tot, tg.wrk / wa.wrk, tg.mma / m.mma, tg.tot / std::max(wa.wrk, m.mma),
           tg.tot / (wa.wrk + m.mma));
  }
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
