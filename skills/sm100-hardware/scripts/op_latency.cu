// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// op_latency.cu: kernel for op_latency.py (see there): dependent chains of warp / CTA primitives, timed with
// clock64 by one thread. The acq_rel atomic is inline PTX to pin that instruction; in CUDA C++ the operation is
// cuda::atomic_ref<int, cuda::thread_scope_device>::fetch_add with acq_rel order.
// Recorded GB300 output: recorded/op_latency.out.
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int REP = 64;

__global__ void k_lat(unsigned long long* out, int* gbuf, int seed) {
  __shared__ int sm[1024];
  __shared__ unsigned long long sm64[256];
  const int tid = threadIdx.x, lane = tid & 31;
  for (int i = tid; i < 1024; i += blockDim.x) sm[i] = (i * 7 + seed) & 1023;
  for (int i = tid; i < 256; i += blockDim.x) sm64[i] = i + seed;
  __syncthreads();
  unsigned long long t[16];
  int x = lane + seed;
  float f = (float)x;
  unsigned long long u = x;
  // 0: shfl chain
  t[0] = clock64();
#pragma unroll 1
  for (int i = 0; i < REP; ++i) x = __shfl_sync(0xffffffffu, x, (x + 1) & 31);
  t[1] = clock64();
  // 1: redux max chain
#pragma unroll 1
  for (int i = 0; i < REP; ++i) x = (int)__reduce_max_sync(0xffffffffu, (unsigned)(x + lane)) & 1023;
  t[2] = clock64();
  // 2: smem load chain
#pragma unroll 1
  for (int i = 0; i < REP; ++i) x = sm[x & 1023];
  t[3] = clock64();
  // 3: syncthreads
#pragma unroll 1
  for (int i = 0; i < REP; ++i) {
    __syncthreads();
    x += sm[(x + i) & 1023];
  }
  t[4] = clock64();
  // 4: ballot + popc chain
#pragma unroll 1
  for (int i = 0; i < REP; ++i) x = __popc(__ballot_sync(0xffffffffu, ((x >> (lane & 7)) & 1) != 0)) + x;
  t[5] = clock64();
  // 5: smem atomic chain (lane 0)
#pragma unroll 1
  for (int i = 0; i < REP; ++i) {
    int v = 0;
    if (lane == 0) v = atomicAdd(&sm[(x & 255)], 1);
    x = __shfl_sync(0xffffffffu, v, 0) + x;
  }
  t[6] = clock64();
  // 6: fp32 dependent fma chain
#pragma unroll 1
  for (int i = 0; i < REP; ++i) f = fmaf(f, 1.0001f, 0.5f);
  t[7] = clock64();
  // 7: 64-bit shfl xor reduction (5 steps) repeated
#pragma unroll 1
  for (int i = 0; i < REP / 8; ++i) {
#pragma unroll
    for (int o = 16; o; o >>= 1) u += __shfl_xor_sync(0xffffffffu, u, o);
  }
  t[8] = clock64();
  // 8: global atomic (acq_rel gpu) chain, lane 0 only
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    int old = 0;
    if (lane == 0) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gbuf + (x & 15)), "r"(1) : "memory");
    x = __shfl_sync(0xffffffffu, old, 0) & 1023;
  }
  t[9] = clock64();
  // 9: global relaxed atomic chain
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    int old = 0;
    if (lane == 0) old = atomicAdd(gbuf + 16 + (x & 15), 1);
    x = __shfl_sync(0xffffffffu, old, 0) & 1023;
  }
  t[10] = clock64();
  // 10: global load (L2 hit) chain via ld.cg
#pragma unroll 1
  for (int i = 0; i < 8; ++i) x = __ldcg(gbuf + 64 + (x & 63)) & 1023;
  t[11] = clock64();
  // 11: expf chain
#pragma unroll 1
  for (int i = 0; i < REP; ++i) f = expf(f * 1e-3f);
  t[12] = clock64();
  if (tid == 0) {
    for (int i = 0; i < 12; ++i) out[blockIdx.x * 16 + i] = t[i + 1] - t[i];
    out[blockIdx.x * 16 + 15] = (unsigned long long)x + (unsigned long long)f + u;
  }
}

extern "C" int lat_launch(int grid, int nt, unsigned long long* out, int* gbuf, int seed, void* stream) {
  k_lat<<<grid, nt, 0, (cudaStream_t)stream>>>(out, gbuf, seed);
  return (int)cudaGetLastError();
}
