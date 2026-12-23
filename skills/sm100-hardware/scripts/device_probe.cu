// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// device_probe.cu: device properties; HBM read bandwidth with LDG (grid-stride, and one chunk per CTA) and with
// 1-D bulk copies (TMA) through a shared-memory ring; mma.sync m16n8k16 BF16 throughput.
// Timing: CUDA events around one launch after a 512 MiB memset (L2 left dirty), best of 10.
// Inline PTX pins the exact load, bulk-copy and mma.sync variants measured; in a kernel prefer the CUDA C++ forms
// (cuda::ptx::cp_async_bulk, cuda::barrier, cuda::ptx::mbarrier_*).
// Build and run: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -std=c++17 -o device_probe device_probe.cu && ./device_probe
// Recorded GB300 output: recorded/device_probe.out.
// Fixed after the recorded run: TMA-ring consumers now fence before releasing a slot (the recorded run did not).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

__global__ void ldg_stream(const uint4* __restrict__ p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int U = 8;
  for (; i + (U - 1) * stride < n; i += U * stride) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint4* a = p + i + u * stride;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(a));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n; i += stride) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) out[0] = acc;
}

// Contiguous chunk per block version: each block reads its own contiguous region.
__global__ void ldg_chunk(const uint4* __restrict__ p, size_t n_per_block, uint32_t* out) {
  uint32_t acc = 0;
  const uint4* base = p + (size_t)blockIdx.x * n_per_block;
  constexpr int U = 8;
  for (size_t i = threadIdx.x; i + (U - 1) * blockDim.x < n_per_block; i += (size_t)U * blockDim.x) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint4* a = base + i + u * blockDim.x;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(a));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

// TMA bulk streaming: one producer thread, consumer warps just touch one word and release.
template <int STAGES, int STAGE_BYTES, int CHUNK>
__global__ void tma_stream(const char* __restrict__ p, size_t bytes_per_block, uint32_t* out) {
  extern __shared__ __align__(1024) char smem[];
  uint64_t* full = (uint64_t*)(smem + STAGES * STAGE_BYTES);
  uint64_t* empty = full + STAGES;
  int nwarps = blockDim.x / 32;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], nwarps - 1); }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  const char* base = p + (size_t)blockIdx.x * bytes_per_block;
  int ntiles = bytes_per_block / STAGE_BYTES;
  if (warp == nwarps - 1) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int t = 0; t < ntiles; ++t) {
        int s = t % STAGES;
        if (t >= STAGES) mbar_wait(&empty[s], ((t / STAGES) - 1) & 1);
        mbar_expect_tx(&full[s], STAGE_BYTES);
        for (int c = 0; c < STAGE_BYTES / CHUNK; ++c)
          bulk_g2s_hint(smem + s * STAGE_BYTES + c * CHUNK, base + (size_t)t * STAGE_BYTES + c * CHUNK, CHUNK, &full[s], pol);
      }
    }
  } else {
    uint32_t acc = 0;
    for (int t = 0; t < ntiles; ++t) {
      int s = t % STAGES;
      mbar_wait(&full[s], (t / STAGES) & 1);
      acc ^= *(volatile uint32_t*)(smem + s * STAGE_BYTES + (warp * 32 + lane) * 4);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // each reader, before the slot is refilled
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    if (acc == 0x12345678u) out[0] = acc;
  }
}

// mma.sync throughput
__global__ void mma_tput(int iters, float* out) {
  uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
  float c[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[j][i] = 0.f;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float s = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) s += c[j][i];
  if (s == 1.2345f) out[0] = s;
}

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int clk = 0, memclk = 0, busw = 0;
  cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0);
  printf("name=%s cc=%d.%d SMs=%d L2=%d MB smemPerBlockOptin=%zu smemPerSM=%zu regsPerSM=%d clk=%d kHz memclk=%d kHz bus=%d bits totalMem=%zu GB persistL2max=%d\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 20,
         prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor, clk, memclk, busw,
         prop.totalGlobalMem >> 30, prop.persistingL2CacheMaxSize);
  const size_t bytes = (size_t)512 << 20;  // 512 MiB
  char* buf;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMemset(buf, 1, bytes));
  char* flush;
  size_t flush_bytes = (size_t)512 << 20;
  CK(cudaMalloc(&flush, flush_bytes));
  uint32_t* out;
  CK(cudaMalloc(&out, 64));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  int nsm = prop.multiProcessorCount;

  auto timeit = [&](const char* name, auto launch) {
    float best = 1e9, tot = 0;
    int reps = 10;
    for (int r = 0; r < reps + 2; ++r) {
      CK(cudaMemsetAsync(flush, r, flush_bytes));
      cudaEventRecord(e0);
      launch();
      cudaEventRecord(e1);
      CK(cudaEventSynchronize(e1));
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      if (r >= 2) { best = fminf(best, ms); tot += ms; }
    }
    CK(cudaGetLastError());
    printf("%-40s best %.2f us  avg %.2f us  -> %.2f TB/s (best)\n", name, best * 1e3, tot / reps * 1e3, bytes / (best * 1e-3) / 1e12);
  };

  for (int bpsm : {1, 2, 4, 8}) {
    for (int threads : {256, 512, 1024}) {
      if (bpsm * threads > 2048) continue;
      char nm[64];
      snprintf(nm, 64, "ldg_stream grid=%dx%d thr=%d", nsm, bpsm, threads);
      timeit(nm, [&] { ldg_stream<<<nsm * bpsm, threads>>>((const uint4*)buf, bytes / 16, out); });
    }
  }
  // chunked: blocks = multiple of nsm, bytes per block divisible
  for (int nb : {nsm, 2 * nsm, 4 * nsm, 1024, 2048, 4096}) {
    size_t per = bytes / 16 / nb;
    if (per * nb * 16 != bytes) { per = bytes / 16 / nb; }
    char nm[64];
    snprintf(nm, 64, "ldg_chunk blocks=%d thr=512", nb);
    timeit(nm, [&] { ldg_chunk<<<nb, 512>>>((const uint4*)buf, per, out); });
  }
  // TMA bulk
  {
    constexpr int ST = 6, SB = 32768;
    auto k = tma_stream<ST, SB, 4096>;
    size_t smem = ST * SB + 2 * ST * 8;
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int nb : {128, 256, 512, 1024, 2048, 4096}) {
      size_t per = bytes / nb;
      if (per % SB) continue;
      char nm[64];
      snprintf(nm, 64, "tma 6x32K chunk4K blocks=%d", nb);
      timeit(nm, [&] { k<<<nb, 128, smem>>>(buf, per, out); });
    }
  }
  {
    constexpr int ST = 4, SB = 49152;
    auto k = tma_stream<ST, SB, 2048>;
    size_t smem = ST * SB + 2 * ST * 8;
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int nb : {128, 256, 512, 1024, 2048}) {
      size_t per = bytes / nb;
      if (per % SB) { continue; }
      char nm[64];
      snprintf(nm, 64, "tma 4x48K chunk2K blocks=%d", nb);
      timeit(nm, [&] { k<<<nb, 128, smem>>>(buf, per, out); });
    }
  }
  {
    constexpr int ST = 8, SB = 16384;
    auto k = tma_stream<ST, SB, 2048>;
    size_t smem = ST * SB + 2 * ST * 8;
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int nb : {256, 512, 1024, 2048, 4096}) {
      size_t per = bytes / nb;
      if (per % SB) continue;
      char nm[64];
      snprintf(nm, 64, "tma 8x16K chunk2K blocks=%d", nb);
      timeit(nm, [&] { k<<<nb, 128, smem>>>(buf, per, out); });
    }
  }
  {
    constexpr int ST = 12, SB = 16384;
    auto k = tma_stream<ST, SB, 16384>;
    size_t smem = ST * SB + 2 * ST * 8;
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int nb : {128, 256, 512, 1024}) {
      size_t per = bytes / nb;
      if (per % SB) continue;
      char nm[64];
      snprintf(nm, 64, "tma 12x16K chunk16K blocks=%d", nb);
      timeit(nm, [&] { k<<<nb, 128, smem>>>(buf, per, out); });
    }
  }
  // mma throughput
  {
    float* fo;
    CK(cudaMalloc(&fo, 64));
    int iters = 4096;
    for (int warps : {4, 8, 16}) {
      for (int bpsm : {1, 2}) {
        int blocks = nsm * bpsm;
        float best = 1e9;
        for (int r = 0; r < 5; ++r) {
          cudaEventRecord(e0);
          mma_tput<<<blocks, warps * 32>>>(iters, fo);
          cudaEventRecord(e1);
          CK(cudaEventSynchronize(e1));
          float ms;
          cudaEventElapsedTime(&ms, e0, e1);
          best = fminf(best, ms);
        }
        double flops = 2.0 * 16 * 8 * 16 * 8.0 * iters * warps * blocks;
        double per_sm_clk = flops / (best * 1e-3) / nsm / (clk * 1e3);
        printf("mma.sync m16n8k16 bf16 warps/blk=%d blk/sm=%d: %.1f TFLOPS  (%.0f FLOP/clk/SM at base clk %d MHz)\n",
               warps, bpsm, flops / (best * 1e-3) / 1e12, per_sm_clk, clk / 1000);
      }
    }
  }
  return 0;
}
